#include "curve_encoder.cpp"
#include <array>
#include <random>
#include <omp.h>
using Feature=std::array<float,14>;
using Counts=std::unordered_map<uint64_t,int64_t>;
static Counts freq;
extern "C" INKZI_EXPORT int windows(const float *xy,const int64_t *so,int first,int last,int seed,Feature *out,int threads){
    std::vector<Counts> counts(threads);
    std::vector<std::vector<Feature>> buf(threads);
    #pragma omp parallel num_threads(threads)
    {
        int tid=omp_get_thread_num();
        auto &dst=buf[tid];
        auto &map=counts[tid];
        std::vector<Point> pts;
        std::vector<double> arc;
        #pragma omp for schedule(static)
        for(int s=first;s<last;s++){
            pts.clear();arc.clear();
            for(int64_t k=so[s];k<so[s+1];k++){
                Point p={xy[2*k],xy[2*k+1]};
                if(!pts.empty()&&(pts.back()-p).squared()==0)continue;
                double dist=pts.empty()?0:arc.back()+sqrt((pts.back()-p).squared());
                arc.push_back(dist);pts.push_back(p);
            }
            int n=pts.size();
            if(n<2)continue;
            std::minstd_rand rng((uint64_t(s+1)*1000003+seed)%2147483647);
            for(int w=0;w<std::min(12,n+1);w++){
                int span=std::min(n-1,spans[std::uniform_int_distribution<int>(0,int(sizeof(spans)/sizeof(spans[0]))-1)(rng)]);
                int i=std::uniform_int_distribution<int>(0,n-span-1)(rng),j=i+span;
                auto a=pts[i],b=pts[j],d=b-a;
                ++map[move_key(int(nearbyint(b.x*grid)-nearbyint(a.x*grid)),int(nearbyint(b.y*grid)-nearbyint(a.y*grid)))];
                double l=arc[j]-arc[i],v=d.squared();
                if(v<=.025*.025 || l*l>=12.25*v)continue;
                Point normal={-d.y,d.x};
                Feature f;double high=0;
                int q=i;
                for(int t=1;t<8;t++){
                    double x=arc[i]+l*t/8;
                    while(q+1<j&&arc[q+1]<x)q++;
                    auto r=pts[q]-a+(pts[q+1]-pts[q])*((x-arc[q])/(arc[q+1]-arc[q]));
                    double u=r.dot(d)/v-t/8.,h=r.dot(normal)/v;
                    f[2*t-2]=u;f[2*t-1]=h;
                    high=std::max(high,u*u+h*h);
                }
                if(high>.035*.035)dst.push_back(f);
            }
        }
    }
    int size=0;
    for(int i=0;i<threads;i++){
        for(auto kv:counts[i])freq[kv.first]+=kv.second;
        std::copy(buf[i].begin(),buf[i].end(),out+size);
        size+=buf[i].size();
    }
    return size;
}
extern "C" INKZI_EXPORT int histogram(int64_t *out){
    int n=0;
    if(out)for(auto kv:freq){
        out[n++]=int32_t(kv.first>>32);out[n++]=int32_t(kv.first);out[n++]=kv.second;
    }
    return int(freq.size());
}
