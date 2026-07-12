/* Unit-test the C CXG1 client (gpu_offload.h) against the live GPU server.
 * Pins a known int4 tensor, matmuls, compares to a plain-C reference.
 * Build: gcc -O2 -DCOLI_GPU_OFFLOAD test_gpu_client.c -o test_gpu_client -lpthread
 * Run:   COLI_GPU_OFFLOAD=10.40.0.2:8110 COLI_GPU_MIN_BATCH=1 ./test_gpu_client */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "gpu_offload.h"

static uint32_t rs=12345;
static uint32_t xr(void){ rs^=rs<<13; rs^=rs>>17; rs^=rs<<5; return rs; }

int main(void){
#ifndef COLI_GPU_OFFLOAD
    printf("built without -DCOLI_GPU_OFFLOAD\n"); return 1;
#else
    if(!gpu_offload_init()){ printf("no COLI_GPU_OFFLOAD / connect failed\n"); return 1; }
    int fails=0;
    int shapes[][2]={{1536,6144},{6144,1536},{100,33}};
    for(int t=0;t<3;t++){
        int O=shapes[t][0], I=shapes[t][1], rb=(I+1)/2;
        uint8_t *q4=malloc((size_t)O*rb);
        float *scale=malloc(O*sizeof(float));
        for(size_t i=0;i<(size_t)O*rb;i++) q4[i]=xr()&0xFF;
        for(int o=0;o<O;o++) scale[o]=0.001f+(xr()%1000)/100000.f;
        int id=gpu_pin_i4(q4,scale,O,I);
        if(id<0){ printf("pin failed shape %dx%d\n",O,I); return 1; }
        for(int S=1;S<=4;S++){
            float *x=malloc((size_t)S*I*sizeof(float));
            float *yg=malloc((size_t)S*O*sizeof(float));
            for(int i=0;i<S*I;i++) x[i]=(float)((int)(xr()%255)-127);
            if(gpu_matmul_id(id,x,yg,S,I,O)!=0){ printf("gpu_matmul failed %dx%d S=%d\n",O,I,S); free(x); free(yg); fails++; continue; }
            /* reference */
            double maxrel=0;
            for(int o=0;o<O;o++){ const uint8_t *w=q4+(size_t)o*rb;
                for(int s=0;s<S;s++){ const float *xs=x+(size_t)s*I; double a=0; int i=0;
                    for(;i+1<I;i+=2){ uint8_t b=w[i>>1]; a+=xs[i]*((int)(b&0xF)-8)+xs[i+1]*((int)(b>>4)-8); }
                    if(i<I){ uint8_t b=w[i>>1]; a+=xs[i]*((int)(b&0xF)-8); }
                    a*=scale[o];
                    double got=yg[(size_t)s*O+o], den=fabs(a)>1?fabs(a):1;
                    double rel=fabs(got-a)/den; if(rel>maxrel) maxrel=rel;
                }
            }
            printf("  [%dx%d] S=%d id=%d: max_rel_err=%.4f %s\n",O,I,S,id,maxrel,
                   maxrel<0.02?"OK":"FAIL");
            if(maxrel>=0.02) fails++;
            free(x); free(yg);
        }
        free(q4); free(scale);
    }
    printf(fails? "FAILURES: %d\n" : "ALL OK\n", fails);
    return fails?1:0;
#endif
}
