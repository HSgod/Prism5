/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#ifndef OPTI_GY06_CAPTURE_H
#define OPTI_GY06_CAPTURE_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "opti_ipc.h"

/* Private loader/module cave format, no public SHM ABI change.
 * Six native calls fit in the 1280 B GY-only cave slice: 320 code + 944 data.
 * Entries are append-only, each published only after native return.
 * Overlap/order ambiguity or overflow makes the entire journal ineligible. */
#define OPTI_GY06_JOURNAL_MAGIC UINT32_C(0x47593036)
#define OPTI_GY06_JOURNAL_MAX 6u
#define OPTI_GY06_JOURNAL_CONCURRENT 1u
#define OPTI_GY06_JOURNAL_OVERFLOW 2u
#define OPTI_GY06_STUB_CAP 320u
#define OPTI_GY06_CAVE_TAIL 2048u
#define OPTI_GY06_SLICE_BYTES 1280u
typedef struct OptiGy06Entry {
    uint32_t done;
    int32_t rc, handle, set_index, start_index, count, category;
    uint32_t captured;
    uint64_t buf_va[2], metadata, rsv0, rsv1;
    uint8_t attr80[80];
} OptiGy06Entry;
typedef struct OptiGy06Journal {
    uint64_t orig_fn; /* first qword deliberately matches OptiEarlySwapData */
    uint32_t magic, next, flags, inflight;
    uint64_t reserved;
    OptiGy06Entry entries[OPTI_GY06_JOURNAL_MAX];
} OptiGy06Journal;
_Static_assert(sizeof(OptiGy06Entry)==152u,"GY06 entry ABI");
_Static_assert(offsetof(OptiGy06Entry,done)==0u && offsetof(OptiGy06Entry,rc)==4u &&
               offsetof(OptiGy06Entry,handle)==8u && offsetof(OptiGy06Entry,set_index)==12u &&
               offsetof(OptiGy06Entry,start_index)==16u && offsetof(OptiGy06Entry,count)==20u &&
               offsetof(OptiGy06Entry,category)==24u && offsetof(OptiGy06Entry,captured)==28u &&
               offsetof(OptiGy06Entry,buf_va)==32u && offsetof(OptiGy06Entry,metadata)==48u &&
               offsetof(OptiGy06Entry,rsv0)==56u && offsetof(OptiGy06Entry,rsv1)==64u &&
               offsetof(OptiGy06Entry,attr80)==72u,"GY06 entry offsets");
_Static_assert(offsetof(OptiGy06Journal,magic)==8u && offsetof(OptiGy06Journal,next)==12u &&
               offsetof(OptiGy06Journal,flags)==16u && offsetof(OptiGy06Journal,inflight)==20u &&
               offsetof(OptiGy06Journal,entries)==32u,"GY06 journal offsets");
_Static_assert(sizeof(OptiGy06Journal)+OPTI_GY06_STUB_CAP<=OPTI_GY06_SLICE_BYTES,"GY06 cave slice");

static inline int opti_gy06_complete(const OptiGy06Journal *j) {
    if (!j || j->magic != OPTI_GY06_JOURNAL_MAGIC || j->flags || j->next > OPTI_GY06_JOURNAL_MAX)
        return -1;
    if (!j->next || j->inflight) return 0;
    for (uint32_t i=0;i<j->next;i++) if (j->entries[i].done != 1u) return 0;
    return 1;
}
static inline int opti_gy06_candidate(const OptiGy06Entry *e) {
    return e && e->done == 1u && e->rc == 0 && e->captured == 1u &&
        e->handle >= 0 && e->set_index >= 0 && e->set_index <= 15 &&
        e->start_index == 2 && e->count == 2 &&
        e->buf_va[0] && e->buf_va[1] && e->buf_va[0]!=e->buf_va[1];
}
/* A later call on the same handle affects the candidate if it replaces its
 * set or overlaps absolute indices 2/3. Even a failed affecting call is
 * treated conservatively; do not assume rollback semantics. Different
 * handles or nonoverlapping distinct sets do not invalidate it. */
static inline int opti_gy06_affects(const OptiGy06Entry *e,const OptiGy06Entry *later) {
    if (later->handle != e->handle) return 0;
    if (later->set_index == e->set_index) return 1;
    if (later->start_index < 0 || later->count < 0) return 1;
    return later->count > 0 && later->start_index < 4 &&
           (int64_t)later->start_index + later->count > 2;
}
static inline int opti_gy06_survives(const OptiGy06Journal *j,uint32_t i) {
    if (opti_gy06_complete(j)!=1 || i>=j->next || !opti_gy06_candidate(&j->entries[i])) return 0;
    for (uint32_t k=i+1;k<j->next;k++) if (opti_gy06_affects(&j->entries[i],&j->entries[k])) return 0;
    return 1;
}
static inline void opti_gy06_to_early(const OptiGy06Entry *e,OptiEarlySwapData *r) {
    memset(r,0,sizeof(*r));
    r->magic=OPTI_EARLY_SWAP_MAGIC; r->calls_seen=1u; r->handle=e->handle;
    r->set_index=e->set_index; r->start_index=e->start_index; r->buf_count=e->count;
    r->category=e->category; r->buf_va[0]=e->buf_va[0]; r->buf_va[1]=e->buf_va[1];
    r->buf0_metadata=e->metadata; r->buf0_rsv0=e->rsv0; r->buf0_rsv1=e->rsv1;
    memcpy(r->attr80,e->attr80,sizeof(r->attr80));
}
#endif
