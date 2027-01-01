#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <numeric>
#include <vector>

// Adapted from matching-market-repair/scale/certificate.h (MIT). Equal quotas 1..8. The graph stays fixed after init(). Ref and
// bonus are read again on each call. Scratch vectors are instance-local.
struct Certificate {
    int n = 0, m = 0, quota = 2;
    std::vector<int> i, j, rank;
    std::vector<std::vector<int>> buy, sell;
    std::vector<char> ref;
    double bonus = .005;

    void init() {
        E = static_cast<int>(i.size());
        assert(j.size() == i.size() && rank.size() == i.size());
        buy.assign(n, {});
        sell.assign(m, {});
        for (int e = 0; e < E; ++e) {
            assert(0 <= i[e] && i[e] < n && 0 <= j[e] && j[e] < m);
            buy[i[e]].push_back(e);
            sell[j[e]].push_back(e);
        }
        // Keep public incidence lists in their original edge order.
        auto priority = sell;
        for (auto& v : priority)
            std::sort(v.begin(), v.end(), [&](int a, int b) {return rank[a] < rank[b];});
        sellers.build(priority, E);
        id.resize(E);
        int k = 0;
        for (auto v : buy) {
            std::sort(v.begin(), v.end(), [&](int a, int b) {return j[a] < j[b];});
            for (int e : v) id[e] = k++;
        }
        L.resize(E); U.resize(E);
        order = buy;
        suffix.resize(E);
        graph.resize(n + m);
        heap.reserve(E); gone.reserve(E); queue.reserve(n + m);
    }

    int solve(const std::vector<double>& low, const std::vector<double>& high,
              std::vector<int>& answer) {
        assert(low.size() == i.size() && high.size() == i.size() && ref.size() == i.size());
        answer.clear();
        for (int e = 0; e < E; ++e) {
            const double x = ref[e] ? bonus : 0.;
            L[e] = low[e] + x;
            U[e] = high[e] + x;
        }
        if (verify(low, high, ref)) {
            for (int e = 0; e < E; ++e) if (ref[e]) answer.push_back(e);
            return 1;
        }
        if (lock(low, high, answer)) return 2;
        answer.clear();
        if (propose(low, high, answer)) return 3;
        return 0;
    }

private:
    int E = 0;
    std::vector<double> L, U, weakest, suffix;
    std::vector<int> id, nb, ns, worst, indeg, queue;
    std::vector<std::vector<int>> graph, order;

    public:
    // L/U must use the original reference even when checking another candidate.
    int reason=0, arcs=0;
    bool candidate(const std::vector<double>& low, const std::vector<double>& high, const std::vector<int>& sol) {
        std::vector<char> in(E,0);
        for (int e : sol) in[e]=1;
        for (int e=0;e<E;e++){
            double x=ref[e]?bonus:0.;
            L[e]=low[e]+x;U[e]=high[e]+x;
        }
        if(sol.empty()) return std::none_of(high.begin(),high.end(),[](double v){return v>0;});
        return verify(low,high,in);
    }
private:
    bool verify(const std::vector<double>& low, const std::vector<double>& high, const std::vector<char>& in) {
        reason=0;arcs=0;
        bool any = false;
        for (int e = 0; e < E; ++e) if (in[e]) {
            if (low[e] <= 0) {reason=1;return false;}
            any = true;
        }
        if (!any) return false;
        weakest.assign(n, std::numeric_limits<double>::infinity());
        worst.assign(m, std::numeric_limits<int>::lowest());
        nb.assign(n, 0); ns.assign(m, 0); indeg.assign(n + m, 0);
        for (auto& row : graph) row.clear();
        for (int e = 0; e < E; ++e) if (in[e]) {
            int a = i[e], b = j[e];
            ++nb[a]; ++ns[b]; ++arcs; assert(nb[a]<=quota && ns[b]<=quota);
            weakest[a] = std::min(weakest[a], L[e]);
            worst[b] = std::max(worst[b], rank[e]);
            graph[n + b].push_back(a); ++indeg[a];
        }
        for (int e = 0; e < E; ++e) if (!in[e] && high[e] > 0) {
            int a = i[e], b = j[e];
            if (nb[a] == quota && U[e] < weakest[a]) continue;
            if (ns[b] < quota || rank[e] < worst[b]) {reason=2;return false;}
            ++arcs; graph[a].push_back(n + b); ++indeg[n + b];
        }
        queue.clear();
        for (int v = 0; v < n + m; ++v) if (!indeg[v]) queue.push_back(v);
        for (std::size_t k = 0; k < queue.size(); ++k)
            for (int w : graph[queue[k]]) if (--indeg[w] == 0) queue.push_back(w);
        if (static_cast<int>(queue.size()) != n+m){reason=3;return false;} return true;
    }

    // Intrusive incidence lists. The first quota+1 entries suffice to
    // decide any lock, as an eligible edge must itself be in the top quota.
    struct List {
        std::vector<int> head, prev, next;
        void build(const std::vector<std::vector<int>>& rows, int count) {
            head.resize(rows.size()); prev.resize(count); next.resize(count);
            for (std::size_t k = 0; k < rows.size(); ++k) {
                int p = -1;
                for (int e : rows[k]) {
                    if (p < 0) head[k] = e;
                    else next[p] = e;
                    prev[e] = p;
                    p = e;
                }
                if (p < 0) head[k] = -1;
                else next[p] = -1;
            }
        }
        void erase(int v, int e) {
            int p = prev[e], q = next[e];
            if (p < 0) head[v] = q;
            else next[p] = q;
            if (q >= 0) prev[q] = p;
        }
        bool top(int v, int e, int quota) const {
            for(int z=head[v];z>=0 && quota>0;z=next[z],--quota) if(e==z) return true;
            return false;
        }
    };
    List sellers, A, B;
    std::vector<int> positive, heap, gone;
    std::vector<char> active, pending;

    bool lock(const std::vector<double>& low, const std::vector<double>& high,
              std::vector<int>& answer) {
        order = buy;
        for (auto& row : order)
            std::sort(row.begin(), row.end(), [&](int e, int h) {
                return U[e] != U[h] ? U[e] > U[h] : j[e] < j[h];
            });
        A.build(order, E);
        B = sellers;
        positive.assign(n, 0);
        for (int e = 0; e < E; ++e) positive[i[e]] += high[e] > 0;
        active.assign(E, 1); pending.assign(E, 0);
        nb.assign(n, quota); ns.assign(m, quota);
        heap.clear(); gone.clear();
        int remaining = E;
        auto erase = [&](int e) {
            A.erase(i[e], e); B.erase(j[e], e);
            positive[i[e]] -= high[e] > 0;
            active[e] = 0; --remaining;
            gone.push_back(e);
        };
        auto valid = [&](int e) {
            if (!active[e] || low[e] <= 0) return false;
            int a = i[e], b = j[e];
            if (!B.top(b, e, ns[b]) || !A.top(a, e, nb[a])) return false;
            // U[e] >= L[e], so count U[h] >= L[e] including e. The
            // (quota+1)-st largest U must be strictly below L[e].
            int f=A.head[a];
            for(int k=0;k<nb[a] && f>=0;k++) f=A.next[f];
            return f < 0 || U[f] < L[e];
        };
        auto later = [&](int x, int y) {return id[x] > id[y];};
        auto visit = [&](const List& list, int v, int q) {
            for (int e = list.head[v]; e >= 0 && q; e = list.next[e], --q) {
                if (!pending[e] && valid(e)) {
                    pending[e] = 1;
                    heap.push_back(e);
                    std::push_heap(heap.begin(), heap.end(), later);
                }
            }
        };
        for (int a = 0; a < n; ++a)
            if (!positive[a]) while (A.head[a] >= 0) erase(A.head[a]);
        for (int a = 0; a < n; ++a) visit(A, a, nb[a]);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later);
            int e = heap.back();
            heap.pop_back(); pending[e] = 0;
            if (!valid(e)) continue;
            int a = i[e], b = j[e];
            answer.push_back(e);
            gone.clear();
            erase(e);
            if (--nb[a] == 0) while (A.head[a] >= 0) erase(A.head[a]);
            if (--ns[b] == 0) while (B.head[b] >= 0) erase(B.head[b]);
            for (std::size_t k = 0; k < gone.size(); ++k) {
                int x = i[gone[k]];
                if (!positive[x]) while (A.head[x] >= 0) erase(A.head[x]);
            }
            // Only vertices incident to a deleted edge changed. Each
            // deleted edge causes at most twice the quota in candidate rechecks.
            for (int h : gone) {
                visit(A, i[h], nb[i[h]]);
                visit(B, j[h], ns[j[h]]);
            }
        }
        if (remaining) return false;
        std::sort(answer.begin(), answer.end());
        return true;
    }

    std::vector<std::array<int, 8>> held;
    std::vector<int> at, batch;
    bool propose(const std::vector<double>& low, const std::vector<double>& high,
                 std::vector<int>& answer) {
        // A buyer's unproposed options are a suffix of this order. Keep
        // uncertain offers with nonpositive midpoint at the end to ensure
        // they participate in the outside-batch bound.
        auto plausible = [&](int e) {return low[e] + high[e] > 0;};
        nb.assign(n, 0); at.assign(n, 0); held.resize(m); for(auto& row:held) row.fill(-1);
        queue.resize(n);
        std::iota(queue.begin(), queue.end(), 0);
        pending.assign(n, 0);
        while (!queue.empty()) {
            batch.clear();
            for (int a : queue) {
                pending[a] = 0;
                auto& row = order[a];
                if (at[a] == 0) {
                    row.clear();
                    for (int e : buy[a]) if (high[e] > 0) row.push_back(e);
                    std::sort(row.begin(), row.end(), [&](int e, int h) {
                        if (plausible(e) != plausible(h)) return plausible(e);
                        double x = L[e] + U[e], y = L[h] + U[h];
                        return x != y ? x > y : j[e] < j[h];
                    });
                    double best = -std::numeric_limits<double>::infinity();
                    for (auto p = row.rbegin(); p != row.rend(); ++p)
                        suffix[*p] = best = std::max(best, U[*p]);
                }
                int end = static_cast<int>(row.size());
                if (at[a] == end) continue;
                double floor = std::numeric_limits<double>::infinity();
                int want = std::min(quota - nb[a], end - at[a]);
                for (int k = 0; k < want; ++k) {
                    int e = row[at[a]++];
                    if (low[e] <= 0) return false;
                    floor = std::min(floor, L[e]);
                    batch.push_back(e);
                }
                if (at[a] != end && floor <= suffix[row[at[a]]]) return false;
            }
            queue.clear();
            // All bids were fixed before processing any rejection.
            for (int e : batch) {
                ++nb[i[e]];
                auto& pair = held[j[e]];
                for (int z=0;z<quota;z++) {
                    int& h=pair[z];
                    if (h < 0 || rank[e] < rank[h]) std::swap(e, h);
                    if (e < 0) break;
                }
                if (e >= 0) {
                    int a = i[e];
                    --nb[a];
                    if (!pending[a]) {queue.push_back(a); pending[a] = 1;}
                }
            }
        }
        for (auto pair : held) for (int e : pair) if (e >= 0) answer.push_back(e);
        std::sort(answer.begin(), answer.end());
        return true;
    }
};
