// Shared evidence for finite, already-observed rays. Score independently at each pose.
__device__ float confirm(float3 v,const float *o,float r,uchar4 rgb,const float *cams,const uchar4 *pics,
                          const float *ranges,const float *opt,int &votes){
    float x=o[3]+r*v.x,y=o[7]+r*v.y,z=o[11]+r*v.z;
    float sum=0;
    votes=0;
    for(int h=0;h<int(opt[0]);h++){
        if(h<10 && (h&1))continue;
        float best=.1f,a=0,b=0,c=0,range=0,par=0;
        int lens=-1;
        for(int j=0;j<4;j++){
            const float *p=cams+(h*4+j)*16;
            float u=x-p[3],w=y-p[7],q=z-p[11];
            float inv=rsqrtf(u*u+w*w+q*q+.0000001f);
            float f=u*p[2]+w*p[6]+q*p[10];
            if(f*inv>best){
                best=f*inv;
                a=u*p[0]+w*p[4]+q*p[8];b=u*p[1]+w*p[5]+q*p[9];c=f;
                float t=(u*v.x+w*v.y+q*v.z)*inv;
                par=1.f-t*t;range=1.f/inv;lens=j;
            }
        }
        if(lens<0||par<.0025f)continue;
        float len=sqrtf(a*a+b*b);
        float scale=opt[1]*atan2f(len,c)/fmaxf(len,1.e-6f);
        int ix=__float2int_rn(383.5f+scale*a),iy=__float2int_rn(383.5f+scale*b);
        if(ix<2||ix>765||iy<2||iy>765)continue;
        int u=(h*4+lens)*P+W*iy+ix;
        float e=fabsf(ranges[u]-range)/(.05f+.024f*range);
        float color=sep(rgb,pics[u]);
        if(e<1.6f&&color<21){
            sum+=fminf(sqrtf(par)*6.f,1.f)/((1.f+e*e)*(1.f+.004f*color*color));
            votes++;
        }
    }
    return sum;
}
extern "C" __global__ void anchors(const int *idx,const float3 *vec,const float *rig,
 const float *cams,const uchar4 *now,const uchar4 *pics,const float *ranges,const float *prior,
 const float *test,float *delta,const float *opt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=int(opt[2]))return;
    int k=idx[i];
    float old=prior[k],alt=test[k];
    float shift=alt/old-1;
    if(fabsf(shift)>.16f)return;
    const float *o=rig+(k/P)*16;
    int n,m;
    float a=confirm(vec[k],o,old,now[k],cams,pics,ranges,opt,n);
    float b=confirm(vec[k],o,alt,now[k],cams,pics,ranges,opt,m);
    if(m>=3 && b>1.05f && b>1.45f*a+.52f && m>=n)delta[k]=shift;
}
extern "C" __global__ void plane(const int *idx,const float3 *vec,const float *rig,const float *prior,
 const float *delta,float *result,const float *opt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=int(opt[2]))return;
    int k=idx[i];
    float base=prior[k],height=rig[(k/P)*16+11]+vec[k].z*base-opt[3];
    if(height<.22f||base<4.f||base>68.f)return;
    float a=0,b=0,w=0;
    int n=0;
    for(int y=-6;y<=6;y++)for(int x=-6;x<=6;x++){
        int p=k+y*W+x;
        float d=delta[p];
        if(!d || fabsf(prior[p]-base)>.10f*base+.08f)continue;
        float wt=1.f/(1.f+.06f*(x*x+y*y));
        a+=d*wt;b+=d*d*wt;w+=wt;n++;
    }
    if(n<6||w<3.0f)return;
    float scale=a/w;
    if(b/w-scale*scale>.0007f||fabsf(scale)<.027f)return;
    float adj=scale*w/(w+6.f);
    float r=base*(1+fminf(.075f,fmaxf(-.075f,adj)));
    if(fabsf(r-base)>.009f*base)result[k]=r;
}
// A minority of unobstructed epochs can reveal a second, much farther layer.
// Evidence must extend in time. Discount chance matches with a broad cost minimum.
extern "C" __global__ void farfit(const int *idx,const float *prior,const uchar4 *now,
  const float *field,float4 *hyp,const float *opt){
    int i=blockIdx.x,k=idx[i],l=threadIdx.x;
    float old=prior[k],num=0,den=0;
    __shared__ float c[D];
    c[l]=field[D*i+l];
    __syncthreads();
    if(l!=0)return;
    int p=max(2,min(D-3,__float2int_rn(logf(old/3.f)/STEP)));
    int best=0;
    float near=0;
    for(int q=0;q<D;q++){
        if(q<=p+16)near=fmaxf(near,c[q]);
        if(c[q]>c[best])best=q;
    }
    float high=c[best];
    if(best<p+32||high<3.15f||high<near*1.75f+1.1f)return;
    float alt=0;
    for(int q=0;q<D;q++){
        if(abs(q-best)>14)alt=fmaxf(alt,c[q]);
        if(abs(q-best)<=10){
            float w=fmaxf(0.f,c[q]-.60f*high);
            num+=w*q;den+=w;
        }
    }
    if(alt>.94f*high || best>D-4)return;
    hyp[k]=make_float4(distanceAt(num/den),high,near,alt);
}
extern "C" __global__ void farvote(const int *idx,const float *prior,const uchar4 *now,const float4 *hyp,
 const float3 *vec,const float *rig,float *result,const float *opt){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=int(opt[2]))return;
    int k=idx[i];float4 a=hyp[k];
    if(a.x==0||result[k]!=0)return;
    float sum=0,w=0;
    int n=0,m=0;
    for(int y=-5;y<=5;y++)for(int x=-5;x<=5;x++){
        int p=k+y*W+x;
        float4 b=hyp[p];
        if(b.x==0||sep(now[k],now[p])>16.f||fabsf(prior[k]-prior[p])>.32f*prior[k])continue;
        m++;
        if(fabsf(a.x-b.x)>.13f*a.x)continue;
        n++;sum+=b.x*b.y;w+=b.y;
    }
    if(n<7||n*3<2*m)return;
    float zfit=.25f*a.x+.75f*sum/w;
    float hfit=rig[(k/P)*16+11]+vec[k].z*zfit-opt[3];
    if(hfit< -12.f||hfit>12.f||zfit<=1.65f*prior[k])return;
    result[k]=-zfit;
}
