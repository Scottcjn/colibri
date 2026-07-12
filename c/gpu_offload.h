/* gpu_offload.h -- remote GPU expert-matmul client (colibri, protocol CXG1).
 *
 * Pins hot int4 expert tensors to a GPU server (C4130 over 40GbE) ONCE, then
 * ships only the activation batch per call. Mirrors the local-CUDA path in
 * matmul_qt: a tensor with gpu_id>=0 and a batch at/above the offload
 * threshold routes here; everything else stays on the VSX/CPU path.
 *
 * OFF unless COLI_GPU_OFFLOAD=host:port is set. Any transport/shape/miss error
 * transparently falls back to CPU -- offload can never change the result, only
 * where the multiply runs. Wire protocol matches coli_gpu_expert_server.py.
 *
 * Build with -DCOLI_GPU_OFFLOAD. Threshold via COLI_GPU_MIN_BATCH (default 8):
 * measured, single-token decode does not pay on the 40GbE+M40 path, batched
 * prefill/MTP-verify does. On a faster resident GPU (V100) lower it to 1.
 */
#ifndef COLI_GPU_OFFLOAD_H
#define COLI_GPU_OFFLOAD_H
#ifdef COLI_GPU_OFFLOAD
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

static int      g_gpu_fd = -1;
static int      g_gpu_min_batch = 8;
static int      g_gpu_next_id = 0;
static pthread_mutex_t g_gpu_lock = PTHREAD_MUTEX_INITIALIZER;

static inline float gpu_half_to_float(uint16_t h){
    uint32_t s=(h>>15)&1, e=(h>>10)&0x1F, m=h&0x3FF, bits;
    if(e==0){ if(m==0) bits=s<<31; else { e=127-15+1; while(!(m&0x400)){m<<=1;e--;} m&=0x3FF;
              bits=(s<<31)|(e<<23)|(m<<13); } }
    else if(e==0x1F) bits=(s<<31)|(0xFF<<23)|(m<<13);
    else bits=(s<<31)|((e-15+127)<<23)|(m<<13);
    float f; memcpy(&f,&bits,4); return f;
}

static int gpu_writeall(int fd, const void *buf, size_t n){
    const char *p=buf; while(n){ ssize_t k=write(fd,p,n); if(k<=0) return -1; p+=k; n-=k; } return 0;
}
static int gpu_readall(int fd, void *buf, size_t n){
    char *p=buf; while(n){ ssize_t k=read(fd,p,n); if(k<=0) return -1; p+=k; n-=k; } return 0;
}

/* connect once; returns 1 on success. COLI_GPU_OFFLOAD="10.40.0.2:8110". */
static int gpu_offload_init(void){
    const char *spec=getenv("COLI_GPU_OFFLOAD");
    if(!spec||!*spec) return 0;
    const char *mb=getenv("COLI_GPU_MIN_BATCH"); if(mb&&*mb) g_gpu_min_batch=atoi(mb);
    char host[128]; int port=8110;
    const char *colon=strrchr(spec,':');
    if(colon){ size_t hl=colon-spec; if(hl>=sizeof host) hl=sizeof host-1;
               memcpy(host,spec,hl); host[hl]=0; port=atoi(colon+1); }
    else { strncpy(host,spec,sizeof host-1); host[sizeof host-1]=0; }
    int fd=socket(AF_INET,SOCK_STREAM,0); if(fd<0) return 0;
    int one=1; setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof one);
    struct sockaddr_in a; memset(&a,0,sizeof a); a.sin_family=AF_INET; a.sin_port=htons(port);
    if(inet_pton(AF_INET,host,&a.sin_addr)!=1){ close(fd); return 0; }
    if(connect(fd,(struct sockaddr*)&a,sizeof a)!=0){ close(fd); return 0; }
    g_gpu_fd=fd;
    fprintf(stderr,"[gpu-offload] connected to %s:%d (min_batch=%d)\n",host,port,g_gpu_min_batch);
    return 1;
}

static inline int gpu_offload_active(void){ return g_gpu_fd>=0; }

/* pin an int4 tensor (fmt==2). Returns a gpu id >=0, or -1 (stay on CPU). */
static int gpu_pin_i4(const uint8_t *q4, const float *scale, int O, int I){
    if(g_gpu_fd<0) return -1;
    int rb=(I+1)/2; int id;
    pthread_mutex_lock(&g_gpu_lock);
    id=g_gpu_next_id++;
    uint32_t hdr[5]={0x31475843u /*'CXG1'*/,1u,(uint32_t)id,(uint32_t)O,(uint32_t)I};
    /* header is MAGIC(4) + op(4) then eid,O,I; send as raw little-endian bytes */
    uint32_t magic=0x31475843u, op=1;
    int ok = gpu_writeall(g_gpu_fd,&magic,4)==0
          && gpu_writeall(g_gpu_fd,&op,4)==0
          && gpu_writeall(g_gpu_fd,&hdr[2],12)==0
          && gpu_writeall(g_gpu_fd,scale,(size_t)O*4)==0
          && gpu_writeall(g_gpu_fd,q4,(size_t)O*rb)==0;
    uint32_t reply[2];
    if(ok && gpu_readall(g_gpu_fd,reply,8)==0 && reply[0]==magic && reply[1]==0){
        pthread_mutex_unlock(&g_gpu_lock); return id;
    }
    g_gpu_fd=-1;  /* protocol desync -> disable, fall back to CPU everywhere */
    pthread_mutex_unlock(&g_gpu_lock);
    return -1;
}

/* y[S,O] = matmul on the pinned expert `id`. Returns 0 on success (y filled),
 * -1 to tell the caller to run the CPU kernel instead. */
static int gpu_matmul_id(int id, const float *x, float *y, int S, int I, int O){
    if(g_gpu_fd<0 || id<0 || S<g_gpu_min_batch) return -1;
    uint32_t magic=0x31475843u, op=2, h[3]={(uint32_t)id,(uint32_t)S,(uint32_t)I};
    pthread_mutex_lock(&g_gpu_lock);
    int ok = gpu_writeall(g_gpu_fd,&magic,4)==0
          && gpu_writeall(g_gpu_fd,&op,4)==0
          && gpu_writeall(g_gpu_fd,h,12)==0
          && gpu_writeall(g_gpu_fd,x,(size_t)S*I*4)==0;
    uint32_t rh[4];
    if(!ok || gpu_readall(g_gpu_fd,rh,16)!=0 || rh[0]!=magic || rh[1]!=0){
        pthread_mutex_unlock(&g_gpu_lock); return -1;
    }
    int rS=rh[2], rO=rh[3];
    if(rS!=S || rO!=O){ g_gpu_fd=-1; pthread_mutex_unlock(&g_gpu_lock); return -1; }
    size_t n=(size_t)S*O;
    uint16_t *buf=malloc(n*2);
    if(!buf || gpu_readall(g_gpu_fd,buf,n*2)!=0){ free(buf); g_gpu_fd=-1;
        pthread_mutex_unlock(&g_gpu_lock); return -1; }
    pthread_mutex_unlock(&g_gpu_lock);
    for(size_t i=0;i<n;i++) y[i]=gpu_half_to_float(buf[i]);
    free(buf);
    return 0;
}
#endif /* COLI_GPU_OFFLOAD */
#endif