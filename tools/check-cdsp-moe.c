// Compare CDSP to independent scalar decoding of the original GGUF.
#include "open_cdsp_moe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do { if (!(x)) { perror(#x); return 1; } } while(0)
static float half(const uint8_t *p) { _Float16 d; memcpy(&d,p,2); return d; }
static void gemv(const uint8_t *w, int type, int n, int m, const float *x, float *y) {
    int a[8192];
    float scale[256], sum[256];
    for (int j=0;j<n/32;j++) {
        float max=0;
        for (int k=0;k<32;k++) max=fmaxf(max,fabsf(x[32*j+k]));
        float d=max/127.f;
        int s=0;
        for (int k=0;k<32;k++) s+=(a[32*j+k]=lrintf(x[32*j+k]*(d ? 1.f/d : 0)));
        scale[j]=(float)(_Float16)d;
        sum[j]=(float)(_Float16)(s*d);
    }
    for (int r=0;r<m;r++) {
        double acc=0;
        for (int j=0;j<n/32;j++) {
            int dot=0;
            if (type==2) {
                for (int i=0;i<32;i++)
                    dot+=(((w[2+i%16]>>(i<16?0:4))&15)-8)*a[j*32+i];
                acc+=dot*scale[j]*half(w);
                w+=18;
            } else if (type==12) {
                int t=j%8;
                const uint8_t *s=w+4;
                int sc=t<4 ? s[t]&63 : (s[t+4]&15)|((s[t-4]>>6)<<4);
                int mn=t<4 ? s[t+4]&63 : (s[t+4]>>4)|((s[t]>>6)<<4);
                for (int i=0;i<32;i++) dot+=((w[16+(t/2)*32+i]>>(4*(t%2)))&15)*a[j*32+i];
                acc+=dot*sc*scale[j]*half(w)-mn*sum[j]*half(w+2);
                if (t==7) w+=144;
            } else {
                for (int k=0;k<32;k++) {
                    int t=j%8, v=w[(t/4)*64+(t%2)*32+k]>>((t&2)*2);
                    int hi=w[128+(t/4)*32+k]>>(2*(t%4));
                    dot+=(((v&15)|((hi&3)<<4))-32)*(int8_t)w[192+2*t+k/16]*a[32*j+k];
                }
                acc+=dot*scale[j]*half(w+208);
                if (j%8==7) w+=210;
            }
        }
        y[r]=acc;
    }
}
static float dot(const float *w,const float *x) {
    double s=0;
    for(int k=0;k<2048;k++) s+=(double)w[k]*x[k];
    return s;
}
static double reference(const uint8_t **w, const float *x, const float *out, struct open_cdsp_moe *m) {
    float scores[256], prob[8], sum=0, best=0;
    for(int i=0;i<256;i++) scores[i]=dot((const float *)w[3]+2048*i,x);
    for(int j=0;j<8;j++) {
        unsigned id=0;
        for(unsigned i=1;i<256;i++) if(scores[i]>scores[id]) id=i;
        if(id!=m->experts[j]) {printf("route %d expected=%u got=%u\n",j,id,m->experts[j]);return INFINITY;}
        if(!j) best=scores[id];
        sum+=(prob[j]=expf(scores[id]-best));
        scores[id]=-INFINITY;
    }
    float y[2048]={0};
    for(int j=-1;j<8;j++) {
        unsigned id=j<0?0:m->experts[j];
        float a[512],g[512],v[2048];
        gemv(w[j<0?5:0]+id*589824,j<0?12:2,2048,512,x,a);
        gemv(w[j<0?6:1]+id*589824,j<0?12:2,2048,512,x,g);
        for(int i=0;i<512;i++) a[i]*=g[i]/(1+expf(-g[i]));
        gemv(w[j<0?7:2]+id*589824,j<0&&m->shared_q6?14:12,512,2048,a,v);
        float weight=j<0?1.f/(1+expf(-dot((const float *)w[4],x))):prob[j]/sum;
        for(int i=0;i<2048;i++) y[i]+=weight*v[i];
    }
    double err=0,norm=0;
    for(int i=0;i<2048;i++){double d=out[i]-y[i];err+=d*d;norm+=(double)y[i]*y[i];}
    printf("ref=%g got=%g ",y[0],out[0]);
    return sqrt(err/norm);
}
int main(int argc,char **argv) {
    if(argc!=4) return 2;
    setbuf(stdout,NULL);
    int model=open(argv[1],O_RDONLY),cache=open(argv[2],O_RDONLY);
    struct ocdsp_moe_index h;
    CHECK(!ocdsp_moe_index_read(cache,model,&h));
    const uint8_t *src=mmap(NULL,h.size,PROT_READ,MAP_PRIVATE,model,0);
    CHECK(src!=MAP_FAILED);
    int fd=open("/dev/open-cdsp",O_RDWR|O_SYNC);
    CHECK(fd>=0);
    struct open_cdsp_bw_req bw={135000000U,135000000U};
    CHECK(!ioctl(fd,OPEN_CDSP_IOC_SET_BW,&bw));
    float *x=mmap(NULL,16<<20,PROT_READ|PROT_WRITE,MAP_SHARED,fd,OPEN_CDSP_MMAP_ARENA_OFF);
    CHECK(x!=MAP_FAILED);
    unsigned n=strtoul(argv[3],NULL,0);
    CHECK(n>0&&n<=40);
    struct open_cdsp_moe m[40]={0};
    int errors=0;
    for(unsigned l=0;l<n;l++) {
        CHECK(!ocdsp_moe_pin(fd,cache,&h,l,m+l));
        m[l].output=8192;
        for(int i=0;i<2048;i++) x[i]=sinf(i*0.733f+l)*0.25f;
        const uint8_t *w[8];
        for(int j=0;j<8;j++) w[j]=src+h.tensor[l][j].offset;
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        CHECK(!ioctl(fd,OPEN_CDSP_IOC_MOE,m+l));
        printf("layer=%u q6=%u cycles=%u ",l,m[l].shared_q6,m[l].cycles);
        double err=reference(w,x,x+2048,m+l);
        printf("L2=%.9g\n",err);
        if(!(err<1e-5)) errors++;
    }
    for(unsigned i=0;i<n;i++) ocdsp_moe_release(fd,m+i);
    printf("failures=%d/%u\n",errors,n);
    return errors!=0;
}
