// Raw native equidistant pair matching. No predicted range enters the cost.
// One block per ray per companion observation. All length units are metres.
#define W 768
#define P (W*W)
#define B 128
#define F (384.f/(95.f*.017453292519943295f))
#define C 383.5f
#define D __device__ __forceinline__
D float3 v(float x,float y,float z){return make_float3(x,y,z);}
D float3 add(float3 a,float3 b,float s=1){return v(a.x+s*b.x,a.y+s*b.y,a.z+s*b.z);}
D float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
D float3 center(const float *a){return v(a[3],a[7],a[11]);}
D float3 ray(const float *a,float x,float y){
    x-=C;y-=C;
    float rho=hypotf(x,y),s=sinf(rho/F)/fmaxf(rho,1.e-7f);
    x*=s;y*=s;
    float z=cosf(rho/F);
    return v(a[0]*x+a[1]*y+a[2]*z,a[4]*x+a[5]*y+a[6]*z,a[8]*x+a[9]*y+a[10]*z);
}
D float2 uv(const float *a,float3 u){
    float x=a[0]*u.x+a[4]*u.y+a[8]*u.z,y=a[1]*u.x+a[5]*u.y+a[9]*u.z,z=a[2]*u.x+a[6]*u.y+a[10]*u.z;
    float r=hypotf(x,y);
    float f=F*atan2f(r,z)/fmaxf(r,1.e-7f);
    return make_float2(C+x*f,C+y*f);
}
D float grey(const uchar4 *a,float x,float y){
    int i=int(x),j=int(y);
    const uchar4 *p=a+j*W+i;
    float fx=x-i,fy=y-j;
    return ((1-fx)*p[0].w+fx*p[1].w)*(1-fy)+((1-fx)*p[W].w+fx*p[W+1].w)*fy;
}
struct Template {
    float3 u,du,dv,off;
    float g[9],variance;
    uchar4 rgb;
};
D Template prepare(const float *a,const float *b,const uchar4 *pic,float2 q){
    Template r;
    r.off=add(center(a),center(b),-1);
    r.u=ray(a,q.x,q.y);
    r.du=add(ray(a,q.x+2,q.y),r.u,-1);
    r.dv=add(ray(a,q.x,q.y+2),r.u,-1);
    float sum=0;
    #pragma unroll
    for(int j=0;j<9;j++){
        float x=q.x+2*(j%3-1),y=q.y+2*(j/3-1);
        r.g[j]=grey(pic,x,y);sum+=r.g[j];
    }
    r.variance=0;
    #pragma unroll
    for(int j=0;j<9;j++){r.g[j]-=sum/9;r.variance+=r.g[j]*r.g[j];}
    r.rgb=pic[int(q.y+.5f)*W+int(q.x+.5f)];
    return r;
}
D float loss(const Template &r,const float *b,const uchar4 *pic,float depth){
    float3 w=add(r.off,r.u,depth);
    float z=w.x*b[2]+w.y*b[6]+w.z*b[10];
    if(z<-.05f*sqrtf(dot(w,w)))return 10.f;
    float2 p=uv(b,w);
    if((p.x-C)*(p.x-C)+(p.y-C)*(p.y-C)>378*378)return 10.f;
    float2 a=uv(b,add(w,r.du,depth)),c=uv(b,add(w,r.dv,depth));
    a.x-=p.x;a.y-=p.y;c.x-=p.x;c.y-=p.y;
    float area=a.x*c.y-a.y*c.x;
    if(area<.36f||area>15.f||fabsf(a.x)+fabsf(c.x)>5||fabsf(a.y)+fabsf(c.y)>5)return 10.f;
    float mu=0,m2=0,cov=0;
    #pragma unroll
    for(int j=0;j<9;j++){
        int h=j%3-1,k=j/3-1;
        float g=grey(pic,p.x+h*a.x+k*c.x,p.y+h*a.y+k*c.y);
        mu+=g;m2+=g*g;cov+=g*r.g[j];
    }
    float den=m2-mu*mu/9;
    if(den<81)return 10.f;
    uchar4 other=pic[int(p.y+.5f)*W+int(p.x+.5f)];
    float color=abs(int(r.rgb.x)-other.x)+abs(int(r.rgb.y)-other.y)+abs(int(r.rgb.z)-other.z);
    // Normalised structural dissimilarity with a bounded raw colour cost.
    return 1.f-cov*rsqrtf(r.variance*den)+.25f*fminf(1.f,color/90.f);
}
struct Pick {float r,cost,gap,sigma;};
D Pick search(const Template &r,const float *b,const uchar4 *pic,bool sync){
    // θ is the angle between the emitting ray and the ray from camera B.
    // cot θ=(range+along)/perp, so the sampling density follows image motion.
    float along=dot(r.off,r.u),perp=sqrtf(fmaxf(0,dot(r.off,r.off)-along*along));
    float lo=atan2f(perp,120.f+along),hi=atan2f(perp,.251f+along);
    Pick miss={0,10,0,0};
    if(perp<.08f || r.variance<144 || hi-lo<3/F)return miss;
    int n=min(1023,int(ceilf((hi-lo)*F/.95f)));
    float step=(hi-lo)/n;
    __shared__ float values[1024],low[B];
    __shared__ int id[B],winner;
    int i=threadIdx.x,where=-1;
    float best=10;
    for(int j=i;j<=n;j+=B){
        float depth=perp/tanf(lo+j*step)-along;
        float e=loss(r,b,pic,depth);
        values[j]=e;
        if(e<best){best=e;where=j;}
    }
    low[i]=best;id[i]=where;
    __syncthreads();
    for(int k=B/2;k>0;k/=2){
        if(i<k && low[i+k]<low[i]){low[i]=low[i+k];id[i]=id[i+k];}
        __syncthreads();
    }
    if(i==0)winner=id[0];
    __syncthreads();
    int j=winner;
    if(j<1||j>=n)return miss;
    float alt=10;
    for(int l=i;l<=n;l+=B)if(abs(l-j)*step*F>3.5f)alt=fminf(alt,values[l]);
    low[i]=alt;
    __syncthreads();
    for(int k=B/2;k>0;k/=2){
        if(i<k)low[i]=fminf(low[i],low[i+k]);
        __syncthreads();
    }
    float second=low[0],x=lo+j*step,dx=step;
    float e=values[j],left=values[j-1]-e,right=values[j+1]-e;
    float q=x+.5f*dx*(left-right)/fmaxf(.00001f,left+right);
    float s=perp/tanf(q)-along;
    float f=loss(r,b,pic,s);
    if(f>e){s=perp/tanf(x)-along;f=e;}
    float length2=perp*perp+(s+along)*(s+along);
    float sigma=length2/(perp*F)+(sync?0.f:.01f*s);
    Pick result={s,f,second-f,sigma};
    __syncthreads();
    return result;
}
extern "C" __global__ void pairs(const int *ids,const float *a4,const float *b4,
 const uchar4 *im,const uchar4 *pic,const int *same,float *out){
    int i=blockIdx.x,k=ids[i],src=k/P;
    float2 q=make_float2(k%W,k/W%W);
    const float *a=a4+16*src;
    float3 d=ray(a,q.x,q.y);
    // Prefer a frontal field of view at distance, independently of model predictions.
    int cam=-1;float best=-2;
    for(int l=0;l<4;l++){
        if(*same && l==src)continue;
        const float *b=b4+16*l;
        float3 u=add(add(center(a),center(b),-1),d,35.f);
        float score=(u.x*b[2]+u.y*b[6]+u.z*b[10])*rsqrtf(dot(u,u));
        if(score>best){best=score;cam=l;}
    }
    if(cam<0||best<-.15f)return;
    const float *b=b4+16*cam;
    im+=P*src;pic+=P*cam;
    Template ref=prepare(a,b,im,q);
    Pick x=search(ref,b,pic,*same);
    if(x.r<=.25f||x.r>120||x.cost>.32f||x.gap<.075f||x.sigma>.16f*x.r)return;
    float2 h=uv(b,add(ref.off,ref.u,x.r));
    __syncthreads();
    Template back=prepare(b,a,pic,h);
    Pick y=search(back,a,im,*same);
    if(y.r<=.25f||y.r>120||y.gap<.055f||y.cost>.34f)return;
    float2 p=uv(a,add(back.off,back.u,y.r));
    float err=hypotf(q.x-p.x,q.y-p.y);
    if(err>1.5f||threadIdx.x)return;
    float *o=out+i*8;
    o[0]=x.r;o[1]=x.sigma;o[2]=x.cost;o[3]=x.gap;o[4]=cam;o[5]=h.x;o[6]=h.y;o[7]=err;
}
