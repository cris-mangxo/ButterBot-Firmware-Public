/* Host smoke test for the pinned PocketSphinx FSG history implementation. */
#include "fsg_history.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static void test_pages(fsg_history_t *history)
{
    const fsg_pnode_ctxt_t context = {{0}};
    for (int32_t round = 0; round < 3; ++round) {
        fsg_hist_entry_t *first = NULL;
        const int32_t records = 2051 + round * 256;
        for (int32_t i = 0; i < records; ++i) {
            fsg_history_entry_add(history, NULL, -1, i + round, i - 1, 0, context);
            if (i == 0)
                first = fsg_history_entry_get(history, 0);
            assert(fsg_history_entry_get(history, 0) == first);
        }
        assert(fsg_history_n_entries(history) == records);
        assert(fsg_history_entry_get(history, records) == NULL);
        for (int32_t i = 0; i < records; ++i) {
            const fsg_hist_entry_t *entry = fsg_history_entry_get(history, i);
            assert(entry->score == i + round && entry->pred == i - 1 && entry->frame == -1);
        }
        fsg_history_reset(history);
        fsg_history_reset(history);
        assert(fsg_history_n_entries(history) == 0);
        assert(fsg_history_entry_get(history, 0) == NULL);
    }
}

static void test_active_cells(fsg_history_t *history)
{
    bin_mdef_t model = {.n_ciphone = 35};
    dict_t dictionary = {.mdef = &model};
    fsg_model_t grammar = {.n_state = 4};
    fsg_link_t first = {.to_state = 0};
    fsg_link_t second = {.to_state = 1};
    fsg_link_t last = {.to_state = 3};
    const fsg_pnode_ctxt_t left = {{1}};
    const fsg_pnode_ctxt_t right = {{2}};

    fsg_history_set_fsg(history, &grammar, &dictionary);
    for (int32_t round = 0; round < 2; ++round) {
        fsg_history_utt_start(history);
        // Insert across bitset words and out of row-major order.
        fsg_history_entry_add(history, &last, 0, 4, -1, 34, left);
        fsg_history_entry_add(history, &second, 0, 9, -1, 0, left);
        fsg_history_entry_add(history, &first, 0, 5, -1, 34, left);
        fsg_history_entry_add(history, &first, 0, 0, -1, 0, left);
        fsg_history_entry_add(history, &first, 0, 2, -1, 0, left);
        fsg_history_entry_add(history, &first, 0, 1, -1, 0, right);
        fsg_history_end_frame(history);
        const int32_t scores[] = {2, 1, 5, 9, 4};
        assert(fsg_history_n_entries(history) == 5);
        for (int32_t i = 0; i < 5; ++i)
            assert(fsg_history_entry_get(history, i)->score == scores[i]);
        assert(fsg_history_entry_get(history, 2)->lc == 34);
        assert(fsg_history_entry_get(history, 3)->fsglink == &second);
        fsg_history_end_frame(history);
        assert(fsg_history_n_entries(history) == 5);
        fsg_history_reset(history);
    }
    fsg_history_set_fsg(history, NULL, NULL);
}

int main(void)
{
    fsg_history_t *history = fsg_history_init(NULL, NULL);
    test_pages(history);
    test_active_cells(history);
    fsg_history_free(history);
    puts("FSG history order, pruning, page growth and clean restart: OK");
    return 0;
}
