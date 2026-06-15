#include "vamana_index.h"
#include "distance.h"
#include "io_utils.h"
#include "timer.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <cstdlib>

// ============================================================================
// Destructor
// ============================================================================

VamanaIndex::~VamanaIndex() {
    if (owns_data_ && data_) {
        std::free(data_);
        data_ = nullptr;
    }
}

// ============================================================================
// Greedy Search  [MODIFIED — Navigation Optimization P2]
// ============================================================================
//
// DATA STRUCTURE CHANGE: std::set → sorted std::vector  (the key perf fix)
// -----------------------------------------------------------------------
// std::set is a red-black tree.  Every insert/erase = heap allocation +
// pointer-chasing.  For L=200 candidates, the whole set fits in ~5 cache
// lines as a vector but spans hundreds of scattered heap nodes as a tree.
//
// We replace it with a flat sorted vector of CandEntry structs:
//
//   struct CandEntry { float dist; uint32_t id; bool expanded; };
//
// The vector is kept sorted by dist at all times using std::inplace_merge
// after each batch of neighbors is appended.  Since we add at most R new
// entries per hop and R << L, inplace_merge is O(R log R + R log L) which
// is faster in practice than R tree insertions due to cache locality.
//
// "expanded" lives as a flag inside CandEntry — no separate structure.
// Finding the best non-expanded node is a single forward linear scan,
// which is branch-predicted well by the CPU and cache-hot.
//
// SCORE SNAPSHOT: no unordered_map, just a plain float[]
// -------------------------------------------------------
// For each hop we need the usefulness score of each neighbor.  Instead of
// building an unordered_map (hash table, heap allocation per hop), we read
// all scores into a plain std::vector<float> parallel to the neighbors list.
// One mutex lock, one tight loop, no hash overhead.
//
// BONUS APPLICATION: threshold comparison only, true distance stored
// ------------------------------------------------------------------
// adjusted_d = d * (1 - BONUS_SCALE * score)  is used ONLY to decide
// whether the candidate enters the list.  The stored value is always d.
// This means the final results are correctly ranked by true distance with
// no re-ranking pass needed in search().
//
// HOP COUNTER and TRAVERSED EDGES: unchanged from previous version.

static constexpr float BONUS_SCALE = 0.10f;

// Internal candidate entry for the sorted-vector candidate set.
struct CandEntry {
    float    dist;      // true L2-squared distance to query
    uint32_t id;        // node id
    bool     expanded;  // true once this node's neighbors have been explored

    // Sort by distance ascending (used by std::sort / std::inplace_merge).
    bool operator<(const CandEntry& o) const {
        return dist < o.dist || (dist == o.dist && id < o.id);
    }
};

std::tuple<
    std::vector<VamanaIndex::Candidate>,
    uint32_t,
    uint32_t,
    std::vector<std::pair<uint32_t, uint32_t>>
>
VamanaIndex::greedy_search(const float* query, uint32_t L) const {

    // ---- Flat sorted candidate list (replaces std::set<Candidate>) ----
    // Capacity: L (kept entries) + R (new batch per hop) + 1 slack.
    // We never let it grow past L after trimming, so no realloc after warmup.
    std::vector<CandEntry> cands;
    cands.reserve(L + 64 + 1);  // 64 > typical R, avoids realloc entirely

    // visited[i]: true once dist(query, i) has been computed.
    // O(1) random access, one bit per entry — cache-efficient for npts_=1M.
    std::vector<bool> visited(npts_, false);

    uint32_t dist_cmps = 0;
    uint32_t hops      = 0;

    // traversed_edges: (u, v) for every edge followed.
    // Reserve generously; push_back will never reallocate in practice.
    std::vector<std::pair<uint32_t, uint32_t>> traversed_edges;
    traversed_edges.reserve(L * 32);  // L hops * ~R=32 neighbors each

    // ---- Seed with start node ----
    float start_dist = compute_l2sq(query, get_vector(start_node_), dim_);
    dist_cmps++;
    cands.push_back({start_dist, start_node_, false});
    visited[start_node_] = true;

    // ---- Main search loop ----
    while (true) {
        // Find the closest non-expanded entry.
        // Linear scan over a contiguous array — very cache-friendly.
        // The array is sorted by dist, so the first non-expanded entry IS
        // the globally closest unvisited candidate.
        auto it = std::find_if(cands.begin(), cands.end(),
                               [](const CandEntry& e){ return !e.expanded; });
        if (it == cands.end())
            break;  // all candidates expanded

        it->expanded = true;
        uint32_t best_node = it->id;
        hops++;

        // Copy neighbor list under node lock (guards parallel build writes).
        std::vector<uint32_t> neighbors;
        {
            std::lock_guard<std::mutex> lock(locks_[best_node]);
            neighbors = graph_[best_node];
        }

        // ---- Snapshot usefulness scores — shard-local lock only ----
        //
        // All neighbors of best_node share the same shard (shard_of(best_node))
        // because the shard is keyed on the SOURCE node u, not destination v.
        // So ONE shard lock covers every score we need for this entire hop.
        //
        // Compared to the old single global mutex:
        //   - We only block threads whose current hop happens to share the same
        //     source-node shard (1/64 of all active threads on average).
        //   - Threads on different shards proceed in parallel with zero contention.
        std::vector<float> scores(neighbors.size(), 0.0f);
        {
            uint32_t sh = shard_of(best_node);
            std::lock_guard<std::mutex> lock(edge_shard_mutex_[sh]);
            for (size_t i = 0; i < neighbors.size(); i++) {
                scores[i] = edge_usefulness(best_node, neighbors[i]);
            }
        }

        // ---- Expand neighbors ----
        // We collect new entries into a small local batch, then merge once.
        std::vector<CandEntry> batch;
        batch.reserve(neighbors.size());

        // Current worst distance in the candidate list (for threshold check).
        // If cands has fewer than L entries, accept everything.
        float worst_dist = (cands.size() < L)
                           ? std::numeric_limits<float>::max()
                           : cands.back().dist;

        for (size_t i = 0; i < neighbors.size(); i++) {
            uint32_t nbr = neighbors[i];

            if (visited[nbr])
                continue;
            visited[nbr] = true;

            float d = compute_l2sq(query, get_vector(nbr), dim_);
            dist_cmps++;

            // Record traversal regardless of whether nbr enters the list.
            traversed_edges.push_back({best_node, nbr});

            // Adjusted distance for threshold comparison ONLY.
            // A higher score gives a lower adjusted_d → easier to enter.
            float adjusted_d = d * (1.0f - BONUS_SCALE * scores[i]);

            if (adjusted_d < worst_dist) {
                batch.push_back({d, nbr, false});
                // Update worst_dist eagerly so we don't admit too many.
                // worst_dist will be recomputed precisely after merge+trim.
                // This is a slight approximation but harmless: at worst we
                // admit a few extra entries that get trimmed right after.
                if (cands.size() + batch.size() >= L) {
                    // Keep worst_dist tight — use d as a proxy.
                    worst_dist = std::max(worst_dist, d);
                }
            }
        }

        if (batch.empty())
            continue;

        // ---- Merge batch into cands, keep sorted, trim to L ----
        // std::inplace_merge requires both halves sorted.
        std::sort(batch.begin(), batch.end());

        size_t old_size = cands.size();
        for (const auto& e : batch)
            cands.push_back(e);

        std::inplace_merge(cands.begin(),
                           cands.begin() + old_size,
                           cands.end());

        // Trim to at most L entries (drop the farthest ones).
        if (cands.size() > L)
            cands.resize(L);

        // Update worst_dist for next iteration.
        worst_dist = cands.back().dist;
    }

    // ---- Convert to Candidate vector (dist, id) sorted by distance ----
    std::vector<Candidate> results;
    results.reserve(cands.size());
    for (const auto& e : cands)
        results.push_back({e.dist, e.id});

    return {results, dist_cmps, hops, traversed_edges};
}

// ============================================================================
// Robust Prune  [MODIFIED — Entropy-Based Edge Pruning P3]
// ============================================================================
//
// Original α-RNG rule:
//   For each candidate c (sorted by dist(node,c) ascending), keep c unless
//   there exists an already-selected neighbor n such that:
//
//       dist(node, c)  >  alpha * dist(c, n)
//
//   i.e., n "covers" c from node's perspective — c is redundant.
//
// Entropy enhancement:
//   Before testing the α-RNG condition for candidate c, we compute how
//   *diverse* c is relative to the already-selected set S:
//
//       diversity(c, S) = min_{n in S} dist(c, n)
//
//   Normalized by dist(node, c) to be scale-invariant:
//
//       norm_div(c) = diversity(c, S) / dist(node, c)    in [0, ∞)
//
//   We clamp norm_div to [0, 1] to keep the bonus bounded, then relax alpha:
//
//       alpha_eff(c) = alpha * (1 + entropy_scale * clamp(norm_div(c), 0, 1))
//
//   Interpretation:
//     - entropy_scale = 0.0 → alpha_eff = alpha exactly  (original behavior)
//     - entropy_scale = 0.3 → a maximally diverse candidate gets up to
//       alpha * 1.3 as its threshold — 30% harder to prune away
//     - entropy_scale = 1.0 → up to alpha * 2.0 for the most diverse edge
//
//   Why this helps:
//     Pure α-RNG greedily prunes based only on proximity, which can create
//     a graph with dense local clusters but poor long-range connectivity.
//     The diversity bonus preserves edges that bridge different regions of
//     the dataset, improving recall especially at low L (few hops budget).
//
//   Why we cap norm_div at 1.0:
//     Without capping, a very far candidate in an empty region could get an
//     arbitrarily large alpha_eff, letting it displace closer useful neighbors.
//     Capping at 1.0 limits the maximum bonus to entropy_scale * alpha,
//     keeping the diversity influence predictable and well-behaved.
//
// Performance:
//   The extra work per candidate is one std::min scan over new_neighbors
//   (already iterated for the α-RNG check), so the asymptotic complexity
//   is unchanged — O(R²) per node as before.  In practice the inner loop
//   is short (≤ R entries) and cache-hot.

void VamanaIndex::robust_prune(uint32_t node,
                               std::vector<Candidate>& candidates,
                               float alpha, uint32_t R,
                               float entropy_scale) {
    candidates.erase(
        std::remove_if(candidates.begin(), candidates.end(),
                       [node](const Candidate& c){ return c.second == node; }),
        candidates.end());

    std::sort(candidates.begin(), candidates.end());

    std::vector<uint32_t> new_neighbors;
    new_neighbors.reserve(R);

    // Pre-allocate a small buffer for pairwise distances to already-selected
    // neighbors.  Reused across candidates to avoid per-candidate allocation.
    std::vector<float> dist_to_selected;
    dist_to_selected.reserve(R);

    for (const auto& [dist_to_node, cand_id] : candidates) {
        if (new_neighbors.size() >= R)
            break;

        // ---- Compute distances from cand_id to all already-selected ----
        // We need these both for the α-RNG check and the diversity computation.
        // Computing them once and reusing saves redundant work compared to
        // separate passes.
        dist_to_selected.clear();
        for (uint32_t selected : new_neighbors) {
            float d_cs = compute_l2sq(get_vector(cand_id),
                                      get_vector(selected), dim_);
            dist_to_selected.push_back(d_cs);
        }

        // ---- Entropy-based effective alpha ----
        // Only computed when entropy_scale > 0 AND there are selected neighbors
        // (no diversity to compute for the very first candidate).
        float alpha_eff = alpha;
        if (entropy_scale > 0.0f && !dist_to_selected.empty()) {
            // diversity = distance to nearest already-selected neighbor.
            float min_d_cs = *std::min_element(dist_to_selected.begin(),
                                               dist_to_selected.end());

            // Normalize: how far is c from its nearest selected neighbor,
            // relative to c's distance from the node being pruned?
            // Values > 1 mean c is "farther from selected" than from node —
            // it's in a genuinely different region.  We clamp to [0,1].
            float norm_div = (dist_to_node > 0.0f)
                             ? (min_d_cs / dist_to_node)
                             : 0.0f;
            if (norm_div > 1.0f) norm_div = 1.0f;

            // Relax alpha proportionally to diversity.
            alpha_eff = alpha * (1.0f + entropy_scale * norm_div);
        }

        // ---- α-RNG check with entropy-adjusted threshold ----
        bool keep = true;
        for (float d_cs : dist_to_selected) {
            if (dist_to_node > alpha_eff * d_cs) {
                keep = false;
                break;
            }
        }
        if (keep)
            new_neighbors.push_back(cand_id);
    }

    graph_[node] = std::move(new_neighbors);
}

// ============================================================================
// Build
// ============================================================================
// Only change from original: unpack the new tuple from greedy_search and
// discard hops/edges — build-time traversals must NOT pollute edge scores.

void VamanaIndex::build(const std::string& data_path, uint32_t R, uint32_t L,
                        float alpha, float gamma, float entropy_scale) {
    entropy_scale_ = entropy_scale;  // store for reference

    std::cout << "Loading data from " << data_path << "..." << std::endl;
    FloatMatrix mat = load_fbin(data_path);
    npts_ = mat.npts;
    dim_  = mat.dims;
    data_ = mat.data.release();
    owns_data_ = true;

    std::cout << "  Points: " << npts_ << ", Dimensions: " << dim_ << std::endl;

    if (L < R) {
        std::cerr << "Warning: L (" << L << ") < R (" << R
                  << "). Setting L = R." << std::endl;
        L = R;
    }

    graph_.resize(npts_);
    locks_ = std::vector<std::mutex>(npts_);

    std::mt19937 rng(42);
    start_node_ = rng() % npts_;
    std::cout << "  Start node: " << start_node_ << std::endl;

    std::vector<uint32_t> perm(npts_);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    uint32_t gamma_R = static_cast<uint32_t>(gamma * R);
    std::cout << "Building index (R=" << R << ", L=" << L
              << ", alpha=" << alpha << ", gamma=" << gamma
              << ", gammaR=" << gamma_R
              << ", entropy_scale=" << entropy_scale << ")..." << std::endl;

    Timer build_timer;

    #pragma omp parallel for schedule(dynamic, 64)
    for (size_t idx = 0; idx < npts_; idx++) {
        uint32_t point = perm[idx];

        auto [candidates, dc, h, edges] = greedy_search(get_vector(point), L);
        (void)dc; (void)h; (void)edges;

        robust_prune(point, candidates, alpha, R, entropy_scale);

        for (uint32_t nbr : graph_[point]) {
            std::lock_guard<std::mutex> lock(locks_[nbr]);
            graph_[nbr].push_back(point);

            if (graph_[nbr].size() > gamma_R) {
                std::vector<Candidate> nbr_cands;
                nbr_cands.reserve(graph_[nbr].size());
                for (uint32_t nn : graph_[nbr]) {
                    float d = compute_l2sq(get_vector(nbr), get_vector(nn), dim_);
                    nbr_cands.push_back({d, nn});
                }
                robust_prune(nbr, nbr_cands, alpha, R, entropy_scale);
            }
        }

        if (idx % 10000 == 0) {
            #pragma omp critical
            {
                std::cout << "\r  Inserted " << idx << " / " << npts_
                          << " points" << std::flush;
            }
        }
    }

    double build_time = build_timer.elapsed_seconds();
    size_t total_edges = 0;
    for (uint32_t i = 0; i < npts_; i++)
        total_edges += graph_[i].size();

    std::cout << "\n  Build complete in " << build_time << " seconds.\n"
              << "  Average out-degree: "
              << (double)total_edges / npts_ << std::endl;
}

// ============================================================================
// Search  [MODIFIED — Navigation Optimization P2]
// ============================================================================
//
// 1. Unpacks hops + traversed_edges from greedy_search.
// 2. No re-ranking — candidates already sorted by TRUE distance.
// 3. Updates edge scores once per query (one lock acquisition).
//    Helpful = node ended up in the final top-L candidate set, not just top-K.
//    This gives a much richer learning signal (top-K=10 vs top-L=up to 200).
// 4. Hop counters accumulated via atomics (no lock).

SearchResult VamanaIndex::search(const float* query, uint32_t K,
                                 uint32_t L) const {
    if (L < K) L = K;

    Timer t;
    auto [candidates, dist_cmps, hops, traversed_edges] =
        greedy_search(query, L);
    double latency = t.elapsed_us();

    // candidates is already sorted by true distance — take top-K directly.
    SearchResult result;
    result.dist_cmps  = dist_cmps;
    result.latency_us = latency;
    result.hops       = hops;
    result.ids.reserve(K);
    for (uint32_t i = 0; i < K && i < candidates.size(); i++)
        result.ids.push_back(candidates[i].second);

    // Atomic hop accumulation (no lock needed).
    total_hops_.fetch_add(hops, std::memory_order_relaxed);
    total_queries_.fetch_add(1,  std::memory_order_relaxed);

    // ---- Update edge scores — one shard lock at a time ----
    //
    // Strategy: group traversed edges by their source-node shard, then
    // process each shard with a single lock acquisition.
    //
    // Why this is better than the old single global lock:
    //   Old: ONE lock, ALL threads serialized, lock held for O(|edges|) time.
    //   New: up to NUM_EDGE_SHARDS locks, each held for O(|edges|/64) time,
    //        and threads on different shards update in parallel.
    //
    // Why we don't hold multiple shard locks simultaneously:
    //   Acquiring multiple locks in an arbitrary order risks deadlock if two
    //   threads each hold one lock the other needs.  By acquiring and releasing
    //   ONE shard lock at a time (process all edges for shard s, release,
    //   then move to shard s+1), we avoid any possibility of deadlock.
    //
    // Build helpful set from ALL top-L candidates (not just top-K).
    // Using a plain std::vector<bool> indexed by node id is faster than
    // unordered_set for the is-helpful lookup — O(1) with no hash overhead.
    {
        // Mark helpful nodes in a flat bitset over [0, npts_).
        // Allocation: ~125 KB for 1M points — fits comfortably in L2 cache.
        std::vector<bool> is_helpful(npts_, false);
        for (const auto& [d, id] : candidates)
            is_helpful[id] = true;

        // Group edges by shard to minimize lock acquisitions.
        // We use a small array of vectors — one per shard.
        // For a typical query with ~1000 traversed edges and 64 shards,
        // each bucket holds ~15 edges on average.
        std::array<std::vector<std::pair<uint32_t,uint32_t>>,
                   NUM_EDGE_SHARDS> by_shard;
        for (const auto& [u, v] : traversed_edges)
            by_shard[shard_of(u)].emplace_back(u, v);

        // Process each shard under its own lock — never hold two simultaneously.
        for (uint32_t s = 0; s < NUM_EDGE_SHARDS; s++) {
            if (by_shard[s].empty()) continue;
            std::lock_guard<std::mutex> lock(edge_shard_mutex_[s]);
            for (const auto& [u, v] : by_shard[s]) {
                auto& score = edge_scores_[s][edge_key(u, v)];
                score.traversals++;
                if (is_helpful[v])
                    score.helpful++;
            }
        }
    }

    return result;
}

// ============================================================================
// Save / Load (unchanged)
// ============================================================================

void VamanaIndex::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open())
        throw std::runtime_error("Cannot open file for writing: " + path);

    out.write(reinterpret_cast<const char*>(&npts_), 4);
    out.write(reinterpret_cast<const char*>(&dim_),  4);
    out.write(reinterpret_cast<const char*>(&start_node_), 4);

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg = graph_[i].size();
        out.write(reinterpret_cast<const char*>(&deg), 4);
        if (deg > 0)
            out.write(reinterpret_cast<const char*>(graph_[i].data()),
                      deg * sizeof(uint32_t));
    }
    std::cout << "Index saved to " << path << std::endl;
}

void VamanaIndex::load(const std::string& index_path,
                       const std::string& data_path) {
    FloatMatrix mat = load_fbin(data_path);
    npts_ = mat.npts;
    dim_  = mat.dims;
    data_ = mat.data.release();
    owns_data_ = true;

    std::ifstream in(index_path, std::ios::binary);
    if (!in.is_open())
        throw std::runtime_error("Cannot open index file: " + index_path);

    uint32_t file_npts, file_dim;
    in.read(reinterpret_cast<char*>(&file_npts), 4);
    in.read(reinterpret_cast<char*>(&file_dim),  4);
    in.read(reinterpret_cast<char*>(&start_node_), 4);

    if (file_npts != npts_ || file_dim != dim_)
        throw std::runtime_error(
            "Index/data mismatch: index has " + std::to_string(file_npts) +
            "x" + std::to_string(file_dim) + ", data has " +
            std::to_string(npts_) + "x" + std::to_string(dim_));

    graph_.resize(npts_);
    locks_ = std::vector<std::mutex>(npts_);

    for (uint32_t i = 0; i < npts_; i++) {
        uint32_t deg;
        in.read(reinterpret_cast<char*>(&deg), 4);
        graph_[i].resize(deg);
        if (deg > 0)
            in.read(reinterpret_cast<char*>(graph_[i].data()),
                    deg * sizeof(uint32_t));
    }

    std::cout << "Index loaded: " << npts_ << " points, " << dim_
              << " dims, start=" << start_node_ << std::endl;
}
