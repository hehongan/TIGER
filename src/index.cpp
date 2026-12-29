#include <algorithm>
#include <utility>
#include <vector>

extern "C" long long extract_pairs(int users, int max_item, int window, int width,
                                   int baseline, const int* offsets, const int* items,
                                   const int* histories, const int* candidates, int* records) {
    std::vector<std::vector<std::pair<int, int>>> postings(max_item + 1);
    for (int user = 0; user < users; ++user) {
        // Index only the suffix. Limiting the gap alone would retain old adjacent pairs.
        const int end = offsets[user + 1];
        const int start = baseline ? offsets[user] : std::max(offsets[user], end - window);
        for (int pos = start; pos < end; ++pos)
            postings[items[pos]].emplace_back(user, pos);
    }
    std::vector<int> slot(max_item + 1, -1);
    long long count = 0;
    for (int user = 0; user < users; ++user) {
        const int* history = histories + user * window;
        const int* beam = candidates + user * width;
        for (int rank = 0; rank < width; ++rank) slot[beam[rank]] = rank;
        for (int gap = 0; gap < window; ++gap) slot[history[gap]] = -1;
        for (int gap = 0; gap < window && history[gap]; ++gap) {
            for (auto [other, source] : postings[history[gap]]) {
                if (other == user) continue;
                for (int dest = source + 1; dest < offsets[other + 1]; ++dest) {
                    int rank = slot[items[dest]];
                    if (rank < 0) continue;
                    if (records) {
                        records[3 * count] = user * width + rank;
                        records[3 * count + 1] = gap;
                        records[3 * count + 2] = dest - source - 1;
                    }
                    ++count;
                }
            }
        }
        for (int rank = 0; rank < width; ++rank) slot[beam[rank]] = -1;
    }
    return count;
}
