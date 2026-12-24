#include "curve_encoder.cpp"
#include <cstring>
#include <array>
#include <omp.h>

using Id=uint16_t;
struct Pack{
    std::vector<Point> pts;
    Tokens raw,cost,jump,word;
    int pack(Id *out){
        int n=raw.size();
        if(phrases.empty()){
            std::copy(raw.begin(),raw.end(),out);
            return n;
        }
        cost.resize(n+1);jump.resize(n);word.resize(n);
        cost[n]=0;
        for(int i=n-1;i>=0;--i){
            cost[i]=cost[i+1]+1;
            jump[i]=1;
            word[i]=raw[i];
            uint64_t key=1024+raw[i];
            for(int w=2;w<=4&&i+w<=n;w++){
                key=key*1024+raw[i+w-1];
                if(cost[i+w]+1>=cost[i])continue;
                auto it=phrases.find(key);
                if(it!=phrases.end()){
                    cost[i]=cost[i+w]+1;
                    jump[i]=w;
                    word[i]=it->second;
                }
            }
        }
        for(int i=0,j=0;i<n;i+=jump[i])out[j++]=word[i];
        return cost[0];
    }
};
extern "C" INKZI_EXPORT int batch(int n,const float *xy,const int64_t *so,const int64_t *ro,
    const int32_t *ids,int slots,const float *shift,const float *mat,Id *out,Id *len,int capacity,int threads){
    int fail=0;
    std::vector<std::vector<Id>> results(n);
    #pragma omp parallel num_threads(threads) reduction(|:fail)
    {
        Pack worker;
        auto &pts=worker.pts;
        auto &raw=worker.raw;
        #pragma omp for schedule(dynamic,16)
        for(int i=0;i<n;i++){
            Point position{0,0};
            raw.clear();
            auto m=mat?mat+i*6:nullptr;
            for(int h=i*slots;h<i*slots+slots&&ids[h]>=0;++h){
                int r=ids[h];
                double dx=shift?shift[h]:0.;
                for(int64_t s=ro[r];s<ro[r+1];s++){
                    pts.clear();
                    for(int64_t j=so[s];j<so[s+1];j++){
                        double x=xy[2*j]+dx,y=xy[2*j+1];
                        Point pt=m?Point{float(x*m[0]+y*m[1]+m[4]),float(x*m[2]+y*m[3]+m[5])}:Point{x,y};
                        if(pts.empty()||(pt-pts.back()).squared()!=0)pts.push_back(pt);
                    }
                    if(!encode_stroke(pts,position,raw))fail=1;
                }
            }
            raw.push_back(0);
            if(raw.size()>=65536||raw.size()<3){fail=1;continue;}
            results[i].resize(raw.size());
            len[i]=worker.pack(results[i].data());
        }
    }
    if(fail)return -1;
    int offset=0;
    for(int i=0;i<n;i++){
        if(offset+len[i]>capacity)return -2;
        memcpy(out+offset,results[i].data(),2*len[i]);
        offset+=len[i];
    }
    return offset;
}
