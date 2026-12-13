// Normalize and rotate the mean at the first position of its four-key pool.
// `first` addresses that member's three M-RoPE positions, or is zero for text.
void write_pool(float ss,uint pos,uint dest,uint norm,uint eps,uint rope,uint freq,uint first) {
    uvec3 at=first!=0 ? uvec3(w[first],w[first+1],w[first+2]) : uvec3(pos-3);
    float inv=inversesqrt(sum64(ss)/128.0+uintBitsToFloat(eps));
    for(uint i=lane;i<128;i+=64) pooled_dims[i]*=inv*readf(norm+i);
    barrier();
    vec2 r;
    for(uint j=0;j<2;j++) {
        uint i=2*lane+j;
        r[j]=pooled_dims[i];
        if(i<rope) {
            uint pair=i%(rope/2), other=i<rope/2 ? i+rope/2 : i-rope/2;
            float angle=float(at[pair%3])*pow(uintBitsToFloat(freq),-2.0*float(pair)/float(rope));
            r[j]=r[j]*cos(angle)+(i<rope/2 ? -1 : 1)*pooled_dims[other]*sin(angle);
        }
    }
    w[dest+pos/4*64+lane]=packHalf2x16(r);
}
