// Causal photometric range hypotheses on native calibrated rays. No semantic masks.
#define D 192
#define W 768
#define P (W*W)
#define STEP .018f
__device__ float sep(const uchar4 a, const uchar4 b) {
    return (abs((int)a.x-b.x)+abs((int)a.y-b.y)+abs((int)a.z-b.z))*(1.f/3);
}
__device__ float distanceAt(float i){ return 3.f*expf(i*STEP); }
__device__ float cost(uchar4 ref,const uchar4 *img,float u,float v){
    int x=int(u),y=int(v);
    float dx=u-x,dy=v-y;
    const uchar4 *p=img+(y*W+x);
    uchar4 a=p[0],b=p[1],c=p[W],d=p[W+1];
    float l0=(1-dx)*(1-dy),l1=dx*(1-dy),l2=(1-dx)*dy,l3=dx*dy;
    float r=l0*a.x+l1*b.x+l2*c.x+l3*d.x;
    float g=l0*a.y+l1*b.y+l2*c.y+l3*d.y;
    float h=l0*a.z+l1*b.z+l2*c.z+l3*d.z;
    return (fabsf(r-ref.x)+fabsf(g-ref.y)+fabsf(h-ref.z))*(1.f/3);
}
extern "C" __global__ void match(const int *idx,const float3 *vec,const float *rig,
 const float *cams,const uchar4 *now,const uchar4 *pics,float *field,const float *opt){
    int i=blockIdx.x, k=idx[i], l=threadIdx.x;
    int m=int(opt[0]);
    float3 v=vec[k];
    float r=distanceAt(l);
    const float *o=rig+(k/P)*16;
    float x=o[3]+r*v.x,y=o[7]+r*v.y,z=o[11]+r*v.z;
    uchar4 center=now[k];
    float sum=0,weight=0,baseline=0;
    int good=0;
    for(int h=0;h<m;h++){
        // One independent colour vote per time. Use the most frontal source lens.
        float best=-1,a=0,b=0,c=0,t=0,par=0;
        int lens=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            const float *p=cams+(h*4+j)*16;
            float u=x-p[3],w=y-p[7],q=z-p[11];
            float inv=rsqrtf(u*u+w*w+q*q+.0000001f);
            float forward=u*p[2]+w*p[6]+q*p[10];
            float score=forward*inv;
            if(score>best){
                best=score;
                a=u*p[0]+w*p[4]+q*p[8];
                b=u*p[1]+w*p[5]+q*p[9];
                c=forward;
                t=u*v.x+w*v.y+q*v.z;
                par=1.f-(t*inv)*(t*inv);
                lens=j;
            }
        }
        if(best<.04f || par<.00055f || t<=0)continue;
        float len=sqrtf(a*a+b*b);
        float scale=opt[1]*atan2f(len,c)/fmaxf(len,1.e-6f);
        float u=383.5f+scale*a, w=383.5f+scale*b;
        if(u<1||u>=766||w<1||w>=766)continue;
        float e=cost(center,pics+(h*4+lens)*P,u,w);
        float power=fminf(1.f,7.f*sqrtf(par));
        // Robust bounded penalty: one foreground intersection cannot veto a whole track.
        float loss=24.f*e/(16.f+e);
        sum+=power*loss;weight+=power;
        if(e<16){ good++; baseline=fmaxf(baseline,par); }
    }
    float vcost=weight>1.15f ? sum/weight : 22.f;
    if(good<3 || baseline<.005f)vcost+=2.8f;
    field[i*D+l]=vcost;
}
extern "C" __global__ void fit(const int *idx, const int *lookup,const float *prior,
  const uchar4 *now,const float *field, float4 *hyp){
    int i=blockIdx.x,k=idx[i],l=threadIdx.x;
    float orig=prior[k],num=0,den=0;
    __shared__ float costs[D];
    // A compact bilateral support window cannot borrow across a strong colour edge.
    for(int j=-2;j<=2;j++){
        for(int x=-2;x<=2;x++){
            int p=k+j*W+x,q=lookup[p];
            if(q<0)continue;
            float diff=sep(now[k],now[p]);
            if(diff>36.f)continue;
            float w=1.f/(1.f+.005f*diff*diff+.075f*(j*j+x*x));
            num+=field[q*D+l]*w; den+=w;
        }
    }
    costs[l]=num/den;
    __syncthreads();
    if(l!=0)return;
    hyp[k]=make_float4(0,0,0,0);
    if(den<3.5f)return;
    int best=0;
    for(int d=1;d<D;d++)if(costs[d]<costs[best])best=d;
    if(best<1||best>=D-1||costs[best]>10.0f)return;
    float low=costs[best],alt=50.f;
    for(int d=0;d<D;d++)if(abs(d-best)>5)alt=fminf(alt,costs[d]);
    int p=max(1,min(D-2,__float2int_rn(logf(orig/3.f)/STEP)));
    float old=fminf(costs[p],fminf(costs[p-1],costs[p+1]));
    float a=costs[best-1]-low,b=costs[best+1]-low;
    float s=distanceAt(best+.5f*(a-b)/fmaxf(a+b,.001f));
    hyp[k]=make_float4(s,low,old-low,alt-low);
}
extern "C" __global__ void validate(const int *idx,const float3 *vec,const float *rig,
 const float *prior,const uchar4 *now,const float4 *hyp,float *result, const float *opt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=int(opt[2]))return;
    int k=idx[i];
    float4 center=hyp[k];
    float old=prior[k];
    float ground=opt[3];
    float height=rig[(k/P)*16+11]+vec[k].z*old-ground;
    if(center.x==0||fabsf(height)<.065f||center.z<.35f||center.w<.08f)return;
    float ratio=center.x/old;
    float delta=fabsf(logf(ratio));
    if(delta<.032f)return;
    bool distant=delta>.30f;
    // A surface far behind the predicted foreground needs a large, repeated
    // photometric contradiction. Do not pull a background onto a nearby occluder.
    if(distant && (ratio<1.f||center.z<3.5f||center.y>8.5f||old<5))return;
    float sum=0,total=0,weight=0,clear=0;
    int agreeing=0,neighbours=0;
    for(int y=-4;y<=4;y++){
        for(int x=-4;x<=4;x++){
            int p=k+y*W+x;
            float4 b=hyp[p];
            if(b.x==0||sep(now[k],now[p])>26)continue;
            if(fabsf(prior[p]-old)>.22f*old+.12f)continue;
            neighbours++;
            float err=fabsf(b.x/center.x-1);
            if(err>.057f)continue;
            float w=(.08f+fminf(b.w,3.f))/(1.f+.12f*(x*x+y*y));
            sum+=b.x*w; weight+=w;
            total+=b.z;clear+=b.w;agreeing++;
        }
    }
    if(agreeing<7||agreeing*2<neighbours||clear<.28f*agreeing||total<.66f*agreeing)return;
    float zfit=.45f*center.x+.55f*(sum/weight);
    float hfit=rig[(k/P)*16+11]+vec[k].z*zfit-ground;
    if(distant){
        if(agreeing<10||total<3.f*agreeing||clear<.38f*agreeing||hfit< -9||hfit>12)return;
        result[k]=-zfit;
    }else{
        if(fabsf(height)<.14f || hfit<-.35f || (center.y>8.5f&&center.w<.55f))return;
        result[k]=zfit;
    }
}
