#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#define C(x) do {auto e=(x); if(e!=cudaSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)
__global__ void transform(unsigned int* out,const unsigned int* in,int count,unsigned salt){
 int idx=blockDim.x*blockIdx.x+threadIdx.x;
 if(idx<count)out[idx]=in[idx]^salt;
}
int main(){
 constexpr int cap=32*1024*1024;
 cudaStream_t st[2];cudaEvent_t start[2],stop[2];
 unsigned char *p[2],*q[2];std::vector<unsigned char> host(cap);
 for(int i=0;i<2;i++){
  int a=0;C(cudaSetDevice(i));C(cudaDeviceCanAccessPeer(&a,i,1-i));if(!a)return 1;
  size_t f,total;C(cudaMemGetInfo(&f,&total));printf("device %d free %zu MiB\n",i,f>>20);if(f<(210u<<20))return 2;
  C(cudaMalloc(p+i,cap)); C(cudaMalloc(q+i,cap));C(cudaMemset(p[i],0x35+i,cap));C(cudaMemset(q[i],0,cap));
  C(cudaStreamCreateWithFlags(st+i,cudaStreamNonBlocking));C(cudaEventCreate(start+i));C(cudaEventCreate(stop+i));C(cudaDeviceSynchronize());
 }
 for(int i=0;i<2;i++){C(cudaSetDevice(i));C(cudaDeviceEnablePeerAccess(1-i,0));}
 for(int i=0;i<2;i++){
  const int size=4*1024*1024;std::vector<unsigned> tmp(size),ret(size);
  for(int j=0;j<size;j++)tmp[j]=(j*0x9e3779b9u) ^ (j>>5) ^ (0x1234abcdu+i);
  C(cudaSetDevice(1-i));C(cudaMemcpy(p[1-i],tmp.data(),size*4,cudaMemcpyHostToDevice));C(cudaDeviceSynchronize());
  C(cudaSetDevice(i));
  for(int pass=0;pass<3;pass++){
   const unsigned salt=pass*0x12343215u;int dev=pass==2?1-i:i;C(cudaSetDevice(i));C(cudaMemset(q[i],0x7e,cap));C(cudaDeviceSynchronize());C(cudaSetDevice(dev));
   if(!pass){C(cudaMemcpyPeerAsync(q[i],i,p[1-i],1-i,size*4,st[i]));}
   else {transform<<<size/256,256,0,st[dev]>>>((unsigned*)q[i],(unsigned*)p[1-i],size,salt);C(cudaGetLastError());}
   C(cudaStreamSynchronize(st[dev]));C(cudaSetDevice(i));C(cudaMemcpy(ret.data(),q[i],size*4,cudaMemcpyDeviceToHost));
   for(int j=0;j<size;j++)if(ret[j]!=(tmp[j]^salt)){printf("FAIL %d->%d pass %d index %d got %08x expect %08x\n",1-i,i,pass,j,ret[j],tmp[j]^salt);return 4;}
  }
  printf("%d->%d DMA, UVA read + write pass 16 MiB\n",1-i,i);
  C(cudaSetDevice(1-i));C(cudaMemset(p[1-i],0x35+1-i,cap));C(cudaDeviceSynchronize());
 }
 for(int b:{65536,524288,cap}){
  int n=b==cap?32:512;
  for(int mode=0;mode<3;mode++){
   std::vector<float> us;
   for(int rep=0;rep<6;rep++){
    for(int i=0;i<2;i++)if(mode==2||mode==i){
     C(cudaSetDevice(i));C(cudaEventRecord(start[i],st[i]));
     for(int j=0;j<n;j++)C(cudaMemcpyPeerAsync(q[i],i,p[1-i],1-i,b,st[i]));
     C(cudaEventRecord(stop[i],st[i]));
    }
    float longest=0;
    for(int i=0;i<2;i++)if(mode==2||mode==i){
     C(cudaSetDevice(i));C(cudaEventSynchronize(stop[i])); float ms;
     C(cudaEventElapsedTime(&ms,start[i],stop[i]));longest=std::max(longest,ms);
     if(rep==5){C(cudaMemcpy(host.data(),q[i],b,cudaMemcpyDeviceToHost));for(int j=0;j<b;j++)if(host[j]!=0x35+1-i)return 3;}
    }
    if(rep)us.push_back(longest*1000/n);
   }
   std::sort(us.begin(),us.end());printf("%s %7d B %.2f us %.2f GB/s verified\n",mode==0?"1->0":mode==1?"0->1":"both",b,us[2],(mode==2?2.:1.)*b/us[2]/1000);
  }
 }
 return 0;
}
