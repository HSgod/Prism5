/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Douglas Fernandes da Silva
 * Adapted from Douglas Fernandes da Silva's Prism5 Final sources.
 */
#include "loader/gy04_policy.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define BASE UINT64_C(0x400000)
#define IMG UINT64_C(0x7180000)
#define TEXT UINT64_C(0x17e9000)

typedef struct Fake {
    uint8_t budget[10], caller[18], flag_set[7], started;
    int reads, writes, starts_on_second_check, read_fail, write_fail, foreign_change;
    uint64_t fail_addr;
} Fake;
static void init(Fake *f) {
    const uint8_t budget[] = {0x49,0xbd,0,0,0xc0,0xbf,0xfe,0xff,0xff,0xff};
    const uint8_t caller[] = {0x4c,0x8d,0x35,0xd2,0xfd,0x9d,0x03,
        0x48,0x89,0xfb,0x4c,0x89,0xf7,0xe8,0x07,0x3c,0xd0,0xff};
    const uint8_t flag_set[] = {0xc6,0x87,0,2,0,0,1};
    memset(f,0,sizeof(*f));
    memcpy(f->budget,budget,sizeof(budget));
    memcpy(f->caller,caller,sizeof(caller));
    memcpy(f->flag_set,flag_set,sizeof(flag_set));
}
static int rd(void *ctx,uint64_t addr,void *dst,size_t n) {
    Fake *f=ctx;
    if (f->read_fail || addr==f->fail_addr) return -1;
    if (addr == BASE+OPTI_GY04_BUDGET_RVA && n==sizeof(f->budget))
        memcpy(dst,f->budget,n);
    else if (addr == BASE+OPTI_GY04_CALLER_RVA && n==sizeof(f->caller))
        memcpy(dst,f->caller,n);
    else if (addr == BASE+OPTI_GY04_FLAG_SET_RVA && n==sizeof(f->flag_set))
        memcpy(dst,f->flag_set,n);
    else if (addr == BASE+OPTI_GY04_STARTED_RVA && n==1) {
        f->reads++;
        if (f->starts_on_second_check && f->reads >= 2) f->started=1;
        memcpy(dst,&f->started,n);
    } else assert(0);
    return 0;
}
static int wr(void *ctx,uint64_t addr,const void *src,size_t n) {
    Fake *f=ctx;
    assert(addr==BASE+OPTI_GY04_BUDGET_RVA+OPTI_GY04_PATCH_INDEX && n==1);
    ++f->writes;
    if (f->write_fail) return -1;
    memcpy(f->budget+OPTI_GY04_PATCH_INDEX,src,n);
    if (f->foreign_change) f->budget[0]=0;
    return 0;
}

int main(void) {
    Fake f;
    OptiGy04Bounds b;
    const char *stage = NULL;
    assert(!opti_gy04_poll_finished(0,0));
    assert(!opti_gy04_poll_finished(1,0));
    assert(!opti_gy04_poll_finished(0,1));
    assert(opti_gy04_poll_finished(1,1));
    assert(opti_gy04_bounds_from_dynlib(BASE,IMG,TEXT,0x2280000,0x5300000,&b)==1);
    assert(b.base==BASE && b.image_size==IMG && b.text_size==TEXT && !b.text_from_vma);
    assert(opti_gy04_bounds_from_dynlib(BASE,IMG,0,0x2280000,0x5300000,&b)==0);
    assert(!b.text_size && !opti_gy04_bounds_confirm_vmas(&b,4,0,4,3));
    assert(!opti_gy04_bounds_confirm_vmas(&b,4,4,4,5));
    assert(opti_gy04_bounds_confirm_vmas(&b,4,5,4,3));
    assert(b.text_size==OPTI_GY04_STATIC_TEXT_BYTES && b.text_from_vma);
    assert(opti_gy04_bounds_from_dynlib(BASE,IMG,0,0,0,&b)==0);
    assert(!opti_gy04_bounds_confirm_vmas(&b,4,4,4,-1));
    assert(opti_gy04_bounds_confirm_vmas(&b,4,4,4,3));
    assert(opti_gy04_bounds_from_dynlib(BASE,0x2000000,0,0,0,&b)==-1);
    assert(!opti_gy04_bounds_confirm_vmas(&b,4,4,4,3));
    assert(opti_gy04_bounds_from_dynlib(BASE,0x2000000,TEXT,0x2280000,0x5300000,&b)==1);
    assert(b.image_size==IMG && b.data_base==0x2280000 && b.data_size==0x5300000);
    assert(opti_gy04_bounds_from_dynlib(BASE,IMG,TEXT,0x2280000,0x1000,&b)==-1);
    /* Data section that starts after flags or cannot cover started flag is refused. */
    assert(opti_gy04_bounds_from_dynlib(BASE,IMG,TEXT,BASE+0x461e750,0x1000,&b)==-1);
    assert(opti_gy04_bounds_from_dynlib(BASE+0x4000,IMG,TEXT,0x2280000,0x5300000,&b)==-1);

    assert(opti_gy04_scope(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE)==1);
    assert(opti_gy04_scope(OPTI_GY04_TITLE,NULL,OPTI_CONSOLE_BASE)==-1);
    assert(opti_gy04_scope(OPTI_GY04_TITLE,"02.003.000",OPTI_CONSOLE_BASE)==0);
    assert(opti_gy04_scope(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_PRO)==0);
    assert(!opti_gy04_scope("PPSA25286",OPTI_GY04_VERSION,OPTI_CONSOLE_BASE));
    assert(opti_gy04_config_ok(OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,OPTI_FG_OFF,0,1,1));
    assert(!opti_gy04_scope("PPSA34579",OPTI_GY04_VERSION,OPTI_CONSOLE_BASE));
    assert(!opti_gy04_scope("PPSA20396",OPTI_GY04_VERSION,OPTI_CONSOLE_BASE));
    assert(!opti_gy04_scope("PPSA20397",OPTI_GY04_VERSION,OPTI_CONSOLE_BASE));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_ON,OPTI_UPSCALER_OFF,OPTI_FG_OFF,0,1,1));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_OFF,OPTI_UPSCALER_OFF,OPTI_FG_OFF,0,1,1));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,OPTI_FG_LSFG,0,1,1));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_FSR31,OPTI_FG_OFF,0,1,1));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,OPTI_FG_OFF,1,1,1));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,OPTI_FG_OFF,0,0,1));
    assert(!opti_gy04_config_ok(OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,OPTI_FG_OFF,0,1,0));

    init(&f); f.read_fail=1;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(!strcmp(stage,"budget_read"));
    init(&f); f.fail_addr=BASE+OPTI_GY04_CALLER_RVA;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(!strcmp(stage,"caller_read"));
    init(&f); f.fail_addr=BASE+OPTI_GY04_STARTED_RVA;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(!strcmp(stage,"started_flag_read"));
    init(&f); f.fail_addr=BASE+OPTI_GY04_FLAG_SET_RVA;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(!strcmp(stage,"flag_set_read"));
    init(&f); f.budget[5]=0xaf;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_MISMATCH);
    init(&f); f.caller[0]=0;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_MISMATCH);
    init(&f); f.flag_set[0]=0;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_MISMATCH);
    init(&f); f.started=1;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_TOO_LATE);
    assert(!f.writes);

    init(&f);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_OFF,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_INELIGIBLE);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,"02.003.000",OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_INELIGIBLE);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_FSR31,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_INELIGIBLE);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,1,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_INELIGIBLE);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,0,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_INELIGIBLE);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,0x2000000,TEXT,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,OPTI_GY04_CALLER_RVA+17u,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE+0x1000,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_NOT_READY);
    assert(!f.writes);

    init(&f); f.starts_on_second_check=1;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==
        OPTI_GY04_CHANGED_AFTER_CLAIM);
    assert(!f.writes);
    init(&f); f.write_fail=1;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_WRITE_UNCERTAIN);
    assert(f.writes==1 && f.budget[5]==0xbf);
    init(&f); f.foreign_change=1;
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_WRITE_UNCERTAIN);
    assert(f.writes==1 && f.budget[0]==0);

    init(&f);
    for (int i=0;i<3;i++) {
        assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_BASE,
            OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_APPLIED);
        assert(f.writes==1 && f.budget[5]==0xaf && f.budget[0]==0x49);
        uint64_t old=UINT64_C(0xfffffffebfc00000), now=0;
        memcpy(&now,f.budget+2,sizeof(now));
        assert(old-now==OPTI_GY04_CUT_BYTES);
        init(&f);
    }
    assert(opti_gy25_apply_auto(OPTI_GY04_TITLE,OPTI_GY04_VERSION,OPTI_CONSOLE_PRO,
        OPTI_MEM_DIET_AUTO,OPTI_UPSCALER_OFF,0,1,BASE,IMG,TEXT,rd,wr,&f,&stage)==OPTI_GY04_INELIGIBLE);
    assert(strcmp(opti_gy04_result_name(OPTI_GY04_APPLIED),"applied_verified")==0);
    puts("GY25 automatic cut without markers, diet OFF / other version refused PASS");
    puts("GY04 policy tests PASS");
    return 0;
}
