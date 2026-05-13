#!/usr/bin/env python3
"""
ePoW GPU Miner
==============
Mina bloques ePoW con GPU. Sin MetaMask. TX firmadas y enviadas automáticamente.

Backend de mining (auto-detectado):
  1. CuPy  — NVIDIA CUDA  (RTX/GTX, más rápido y fiable)
  2. OpenCL — AMD / Intel  (fallback)

Instalación:
  # NVIDIA (elige según tu versión de CUDA — "nvidia-smi" te lo dice):
  pip install cupy-cuda12x        # CUDA 12.x  (RTX 30/40 series)
  pip install cupy-cuda11x        # CUDA 11.x  (RTX 20 series, algunas 30)

  # AMD / Intel (OpenCL):
  pip install pyopencl numpy

  # Siempre necesario:
  pip install web3 python-dotenv

Uso:
  # Base Sepolia (testnet):
  python gpu_miner.py --contract 0xADDR --key 0xKEY --testnet

  # Base Mainnet:
  python gpu_miner.py --contract 0xADDR --key 0xKEY

  # Opciones:
  --message "texto"   Mensaje en el bloque (máx 51 chars)
  --batch 4000000     Hashes por lanzamiento GPU
"""

import os, sys, time, random, struct, argparse, hashlib
from web3 import Web3
from eth_account import Account

# ── Detección de backend GPU ──────────────────────────────────────────────────
try:
    import cupy as cp
    HAS_CUDA = True
except ImportError:
    HAS_CUDA = False
    cp = None

try:
    import pyopencl as cl
    import numpy as np
    HAS_OPENCL = True
except ImportError:
    HAS_OPENCL = False
    np = None

if not HAS_CUDA and not HAS_OPENCL:
    try:
        import numpy as np
    except ImportError:
        pass

# ── RPCs públicos ─────────────────────────────────────────────────────────────
RPCS = {
    'base':        ['https://mainnet.base.org','https://base-rpc.publicnode.com','https://rpc.ankr.com/base'],
    'baseSepolia': ['https://sepolia.base.org','https://base-sepolia-rpc.publicnode.com','https://rpc.ankr.com/base_sepolia'],
}

ABI = [
    {"inputs":[],"name":"getMiningInfo","outputs":[
        {"name":"challenge","type":"bytes32"},{"name":"target","type":"uint256"},
        {"name":"currentBits","type":"uint8"},{"name":"totalBlocks","type":"uint256"},
        {"name":"pool","type":"uint256"},{"name":"nextReward","type":"uint256"},
        {"name":"devFunds","type":"uint256"},
    ],"stateMutability":"view","type":"function"},
    {"inputs":[{"name":"nonce","type":"uint256"},{"name":"message","type":"string"}],
     "name":"mine","outputs":[],"stateMutability":"nonpayable","type":"function"},
    {"inputs":[{"name":"","type":"address"}],"name":"isRegistered",
     "outputs":[{"name":"","type":"bool"}],"stateMutability":"view","type":"function"},
    {"inputs":[
        {"name":"nonce","type":"uint256"},{"name":"message","type":"string"},
        {"name":"miner","type":"address"},
    ],"name":"verifySolution","outputs":[
        {"name":"valid","type":"bool"},{"name":"solutionHash","type":"bytes32"},
        {"name":"hashValue","type":"uint256"},{"name":"meetsTarget","type":"bool"},
        {"name":"notUsed","type":"bool"},
    ],"stateMutability":"view","type":"function"},
]

# ══════════════════════════════════════════════════════════════════════════════
# CUDA kernel (CuPy / NVCC)
# ══════════════════════════════════════════════════════════════════════════════
CUDA_SRC = r"""
/*
 * ePoW keccak-256 miner - CUDA C (NVCC / CuPy)
 * Keccak-256 identical to Ethereum / Solidity.
 */

#define ROT64(x,n) (((unsigned long long)(x) << (n)) | ((unsigned long long)(x) >> (64-(n))))

typedef unsigned long long u64;
typedef unsigned int       u32;
typedef unsigned char      u8;

__device__ __forceinline__ void keccakf(u64 s[25]) {
    u64 c[5], v, w;

    #pragma unroll
    for (int r = 0; r < 24; r++) {
        /* Theta */
        c[0]=s[0]^s[5]^s[10]^s[15]^s[20];
        c[1]=s[1]^s[6]^s[11]^s[16]^s[21];
        c[2]=s[2]^s[7]^s[12]^s[17]^s[22];
        c[3]=s[3]^s[8]^s[13]^s[18]^s[23];
        c[4]=s[4]^s[9]^s[14]^s[19]^s[24];

        v=c[4]^ROT64(c[1],1); s[0]^=v;s[5]^=v;s[10]^=v;s[15]^=v;s[20]^=v;
        v=c[0]^ROT64(c[2],1); s[1]^=v;s[6]^=v;s[11]^=v;s[16]^=v;s[21]^=v;
        v=c[1]^ROT64(c[3],1); s[2]^=v;s[7]^=v;s[12]^=v;s[17]^=v;s[22]^=v;
        v=c[2]^ROT64(c[4],1); s[3]^=v;s[8]^=v;s[13]^=v;s[18]^=v;s[23]^=v;
        v=c[3]^ROT64(c[0],1); s[4]^=v;s[9]^=v;s[14]^=v;s[19]^=v;s[24]^=v;

        /* Rho + Pi - fully unrolled
         * Lane order follows Pi orbit: 1->10->7->11->17->18->3->5->16->8->
         *   21->24->4->15->23->19->13->12->2->20->14->22->9->6->1
         * Rotation = rho[source_index], not rho[dest_index] */
        v=s[1];
        w=s[10]; s[10]=ROT64(v, 1); v=w;  /* rho[1]=1   */
        w=s[ 7]; s[ 7]=ROT64(v, 3); v=w;  /* rho[10]=3  */
        w=s[11]; s[11]=ROT64(v, 6); v=w;  /* rho[7]=6   */
        w=s[17]; s[17]=ROT64(v,10); v=w;  /* rho[11]=10 */
        w=s[18]; s[18]=ROT64(v,15); v=w;  /* rho[17]=15 */
        w=s[ 3]; s[ 3]=ROT64(v,21); v=w;  /* rho[18]=21 */
        w=s[ 5]; s[ 5]=ROT64(v,28); v=w;  /* rho[3]=28  */
        w=s[16]; s[16]=ROT64(v,36); v=w;  /* rho[5]=36  */
        w=s[ 8]; s[ 8]=ROT64(v,45); v=w;  /* rho[16]=45 */
        w=s[21]; s[21]=ROT64(v,55); v=w;  /* rho[8]=55  */
        w=s[24]; s[24]=ROT64(v, 2); v=w;  /* rho[21]=2  */
        w=s[ 4]; s[ 4]=ROT64(v,14); v=w;  /* rho[24]=14 */
        w=s[15]; s[15]=ROT64(v,27); v=w;  /* rho[4]=27  */
        w=s[23]; s[23]=ROT64(v,41); v=w;  /* rho[15]=41 */
        w=s[19]; s[19]=ROT64(v,56); v=w;  /* rho[23]=56 */
        w=s[13]; s[13]=ROT64(v, 8); v=w;  /* rho[19]=8  */
        w=s[12]; s[12]=ROT64(v,25); v=w;  /* rho[13]=25 */
        w=s[ 2]; s[ 2]=ROT64(v,43); v=w;  /* rho[12]=43 */
        w=s[20]; s[20]=ROT64(v,62); v=w;  /* rho[2]=62  */
        w=s[14]; s[14]=ROT64(v,18); v=w;  /* rho[20]=18 */
        w=s[22]; s[22]=ROT64(v,39); v=w;  /* rho[14]=39 */
        w=s[ 9]; s[ 9]=ROT64(v,61); v=w;  /* rho[22]=61 */
        w=s[ 6]; s[ 6]=ROT64(v,20); v=w;  /* rho[9]=20  */
              s[ 1]=ROT64(v,44);           /* rho[6]=44  */

        /* Chi */
        #pragma unroll
        for (int j=0; j<25; j+=5) {
            c[0]=s[j];c[1]=s[j+1];c[2]=s[j+2];c[3]=s[j+3];c[4]=s[j+4];
            s[j  ]^=(~c[1])&c[2]; s[j+1]^=(~c[2])&c[3];
            s[j+2]^=(~c[3])&c[4]; s[j+3]^=(~c[4])&c[0];
            s[j+4]^=(~c[0])&c[1];
        }

        /* Iota - round constants as ULL (NVCC handles 64-bit correctly) */
        const u64 RC[24] = {
            0x0000000000000001ULL, 0x0000000000008082ULL,
            0x800000000000808AULL, 0x8000000080008000ULL,
            0x000000000000808BULL, 0x0000000080000001ULL,
            0x8000000080008081ULL, 0x8000000000008009ULL,
            0x000000000000008AULL, 0x0000000000000088ULL,
            0x0000000080008009ULL, 0x000000008000000AULL,
            0x000000008000808BULL, 0x800000000000008BULL,
            0x8000000000008089ULL, 0x8000000000008003ULL,
            0x8000000000008002ULL, 0x8000000000000080ULL,
            0x000000000000800AULL, 0x800000008000000AULL,
            0x8000000080008081ULL, 0x8000000000008080ULL,
            0x0000000080000001ULL, 0x8000000080008008ULL,
        };
        s[0] ^= RC[r];
    }
}

/* -- Test kernel -- */
extern "C" __global__ void keccak_test(
    const u8* inp, int len, u8* out
) {
    if (blockIdx.x * blockDim.x + threadIdx.x != 0) return;

    u8 buf[136];
    u64 st[25];

    for (int i=0;    i<len;  i++) buf[i] = inp[i];
    for (int i=len;  i<136;  i++) buf[i] = 0;
    buf[len]  |= 0x01;
    buf[135]  |= 0x80;

    for (int i=0; i<25; i++) st[i] = 0ULL;
    for (int i=0; i<17; i++) {
        u64 lane = 0ULL;
        for (int b=0; b<8; b++) lane |= ((u64)buf[i*8+b]) << (b*8);
        st[i] = lane;
    }
    keccakf(st);

    for (int i=0; i<4; i++) {
        u64 lane = st[i];
        out[i*8+0]=(u8)lane;       out[i*8+1]=(u8)(lane>>8);
        out[i*8+2]=(u8)(lane>>16); out[i*8+3]=(u8)(lane>>24);
        out[i*8+4]=(u8)(lane>>32); out[i*8+5]=(u8)(lane>>40);
        out[i*8+6]=(u8)(lane>>48); out[i*8+7]=(u8)(lane>>56);
    }
}

/* -- Mining kernel -- */
extern "C" __global__ void mine_kernel(
    const u8* __restrict__ base_buf,   /* challenge(32)+miner(20)+message(msg_len) */
    int                    base_len,   /* 52 + msg_len */
    const u8* __restrict__ nonce_hi,  /* 24 bytes nonce prefix (fixed per session) */
    u64                    nonce_base,/* base del contador aleatorio por batch     */
    const u8* __restrict__ target_buf,/* 32 bytes big-endian target               */
    u64*                   result,    /* nonce_lo encontrado                       */
    int*                   found_flag /* atomic flag: 0=searching 1=found          */
) {
    if (*found_flag) return;

    u64 gid      = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 nonce_lo = nonce_base + gid;
    int msg_len  = base_len - 52;
    int total    = 84 + msg_len;

    /* Construir input: challenge(32)+miner(20)+nonce_hi(24)+nonce_lo(8,BE)+msg */
    u8 buf[136];
    for (int i=0;  i<52;     i++) buf[i]    = base_buf[i];
    for (int i=0;  i<24;     i++) buf[52+i] = nonce_hi[i];
    buf[76]=(u8)(nonce_lo>>56); buf[77]=(u8)(nonce_lo>>48);
    buf[78]=(u8)(nonce_lo>>40); buf[79]=(u8)(nonce_lo>>32);
    buf[80]=(u8)(nonce_lo>>24); buf[81]=(u8)(nonce_lo>>16);
    buf[82]=(u8)(nonce_lo>> 8); buf[83]=(u8)(nonce_lo);
    for (int i=0;  i<msg_len; i++) buf[84+i] = base_buf[52+i];
    for (int i=total; i<136;  i++) buf[i] = 0;
    buf[total] |= 0x01;
    buf[135]   |= 0x80;

    /* Keccak state */
    u64 st[25];
    for (int i=0; i<25; i++) st[i] = 0ULL;
    for (int i=0; i<17; i++) {
        u64 lane = 0ULL;
        for (int b=0; b<8; b++) lane |= ((u64)buf[i*8+b]) << (b*8);
        st[i] = lane;
    }
    keccakf(st);

    /* Extraer hash (32 bytes, little-endian lanes) */
    u8 hash[32];
    for (int i=0; i<4; i++) {
        u64 lane = st[i];
        hash[i*8+0]=(u8)lane;       hash[i*8+1]=(u8)(lane>>8);
        hash[i*8+2]=(u8)(lane>>16); hash[i*8+3]=(u8)(lane>>24);
        hash[i*8+4]=(u8)(lane>>32); hash[i*8+5]=(u8)(lane>>40);
        hash[i*8+6]=(u8)(lane>>48); hash[i*8+7]=(u8)(lane>>56);
    }

    /* Comparar hash <= target (big-endian, MSB primero) */
    bool valid = true;
    for (int i=0; i<32; i++) {
        if (hash[i] < target_buf[i]) break;
        if (hash[i] > target_buf[i]) { valid = false; break; }
    }

    if (valid && atomicCAS(found_flag, 0, 1) == 0)
        result[0] = nonce_lo;
}
"""

# ══════════════════════════════════════════════════════════════════════════════
# OpenCL kernel (AMD / Intel fallback) — misma lógica, M64 para evitar bug
# __constant ulong de NVIDIA ya no aplica aquí (solo AMD/Intel)
# ══════════════════════════════════════════════════════════════════════════════
OPENCL_SRC = r"""
#define ROT64(x,n) (((ulong)(x)<<(n))|((ulong)(x)>>(64-(n))))
#define M64(hi,lo) (((ulong)((uint)(hi))<<32)|(ulong)((uint)(lo)))

void keccakf(ulong s[25]) {
    ulong c[5],v,w; int r,j;
    for(r=0;r<24;r++){
        c[0]=s[0]^s[5]^s[10]^s[15]^s[20]; c[1]=s[1]^s[6]^s[11]^s[16]^s[21];
        c[2]=s[2]^s[7]^s[12]^s[17]^s[22]; c[3]=s[3]^s[8]^s[13]^s[18]^s[23];
        c[4]=s[4]^s[9]^s[14]^s[19]^s[24];
        v=c[4]^ROT64(c[1],1);s[0]^=v;s[5]^=v;s[10]^=v;s[15]^=v;s[20]^=v;
        v=c[0]^ROT64(c[2],1);s[1]^=v;s[6]^=v;s[11]^=v;s[16]^=v;s[21]^=v;
        v=c[1]^ROT64(c[3],1);s[2]^=v;s[7]^=v;s[12]^=v;s[17]^=v;s[22]^=v;
        v=c[2]^ROT64(c[4],1);s[3]^=v;s[8]^=v;s[13]^=v;s[18]^=v;s[23]^=v;
        v=c[3]^ROT64(c[0],1);s[4]^=v;s[9]^=v;s[14]^=v;s[19]^=v;s[24]^=v;
        v=s[1];
        w=s[10];s[10]=ROT64(v, 1);v=w; w=s[ 7];s[ 7]=ROT64(v, 3);v=w;
        w=s[11];s[11]=ROT64(v, 6);v=w; w=s[17];s[17]=ROT64(v,10);v=w;
        w=s[18];s[18]=ROT64(v,15);v=w; w=s[ 3];s[ 3]=ROT64(v,21);v=w;
        w=s[ 5];s[ 5]=ROT64(v,28);v=w; w=s[16];s[16]=ROT64(v,36);v=w;
        w=s[ 8];s[ 8]=ROT64(v,45);v=w; w=s[21];s[21]=ROT64(v,55);v=w;
        w=s[24];s[24]=ROT64(v, 2);v=w; w=s[ 4];s[ 4]=ROT64(v,14);v=w;
        w=s[15];s[15]=ROT64(v,27);v=w; w=s[23];s[23]=ROT64(v,41);v=w;
        w=s[19];s[19]=ROT64(v,56);v=w; w=s[13];s[13]=ROT64(v, 8);v=w;
        w=s[12];s[12]=ROT64(v,25);v=w; w=s[ 2];s[ 2]=ROT64(v,43);v=w;
        w=s[20];s[20]=ROT64(v,62);v=w; w=s[14];s[14]=ROT64(v,18);v=w;
        w=s[22];s[22]=ROT64(v,39);v=w; w=s[ 9];s[ 9]=ROT64(v,61);v=w;
        w=s[ 6];s[ 6]=ROT64(v,20);v=w; s[ 1]=ROT64(v,44);
        for(j=0;j<25;j+=5){
            c[0]=s[j];c[1]=s[j+1];c[2]=s[j+2];c[3]=s[j+3];c[4]=s[j+4];
            s[j  ]^=(~c[1])&c[2];s[j+1]^=(~c[2])&c[3];
            s[j+2]^=(~c[3])&c[4];s[j+3]^=(~c[4])&c[0];s[j+4]^=(~c[0])&c[1];
        }
        switch(r){
            case  0:s[0]^=M64(0x00000000,0x00000001);break;
            case  1:s[0]^=M64(0x00000000,0x00008082);break;
            case  2:s[0]^=M64(0x80000000,0x0000808A);break;
            case  3:s[0]^=M64(0x80000000,0x80008000);break;
            case  4:s[0]^=M64(0x00000000,0x0000808B);break;
            case  5:s[0]^=M64(0x00000000,0x80000001);break;
            case  6:s[0]^=M64(0x80000000,0x80008081);break;
            case  7:s[0]^=M64(0x80000000,0x00008009);break;
            case  8:s[0]^=M64(0x00000000,0x0000008A);break;
            case  9:s[0]^=M64(0x00000000,0x00000088);break;
            case 10:s[0]^=M64(0x00000000,0x80008009);break;
            case 11:s[0]^=M64(0x00000000,0x8000000A);break;
            case 12:s[0]^=M64(0x00000000,0x8000808B);break;
            case 13:s[0]^=M64(0x80000000,0x0000008B);break;
            case 14:s[0]^=M64(0x80000000,0x00008089);break;
            case 15:s[0]^=M64(0x80000000,0x00008003);break;
            case 16:s[0]^=M64(0x80000000,0x00008002);break;
            case 17:s[0]^=M64(0x80000000,0x00000080);break;
            case 18:s[0]^=M64(0x00000000,0x0000800A);break;
            case 19:s[0]^=M64(0x80000000,0x8000000A);break;
            case 20:s[0]^=M64(0x80000000,0x80008081);break;
            case 21:s[0]^=M64(0x80000000,0x00008080);break;
            case 22:s[0]^=M64(0x00000000,0x80000001);break;
            case 23:s[0]^=M64(0x80000000,0x80008008);break;
        }
    }
}
__kernel void keccak_test(__global const uchar* inp,int len,__global uchar* out){
    if(get_global_id(0)!=0)return;
    uchar buf[136];ulong st[25];int i,b;
    for(i=0;i<len;i++)buf[i]=inp[i];
    for(i=len;i<136;i++)buf[i]=0;
    buf[len]|=0x01;buf[135]|=0x80;
    for(i=0;i<25;i++)st[i]=0UL;
    for(i=0;i<17;i++){ulong lane=0UL;for(b=0;b<8;b++)lane|=((ulong)buf[i*8+b])<<(b*8);st[i]=lane;}
    keccakf(st);
    for(i=0;i<4;i++){ulong lane=st[i];
        out[i*8+0]=(uchar)lane;out[i*8+1]=(uchar)(lane>>8);out[i*8+2]=(uchar)(lane>>16);out[i*8+3]=(uchar)(lane>>24);
        out[i*8+4]=(uchar)(lane>>32);out[i*8+5]=(uchar)(lane>>40);out[i*8+6]=(uchar)(lane>>48);out[i*8+7]=(uchar)(lane>>56);}
}
__kernel void mine_kernel(__global const uchar* base_buf,int base_len,__global const uchar* nonce_hi,ulong nonce_base,__global const uchar* target_buf,__global ulong* result,__global volatile int* found_flag){
    if(*found_flag)return;
    ulong gid=get_global_id(0),nonce_lo=nonce_base+gid;
    int msg_len=base_len-52,total=84+msg_len;
    uchar buf[136];int i,b;
    for(i=0;i<52;i++)buf[i]=base_buf[i];
    for(i=0;i<24;i++)buf[52+i]=nonce_hi[i];
    buf[76]=(uchar)(nonce_lo>>56);buf[77]=(uchar)(nonce_lo>>48);buf[78]=(uchar)(nonce_lo>>40);buf[79]=(uchar)(nonce_lo>>32);
    buf[80]=(uchar)(nonce_lo>>24);buf[81]=(uchar)(nonce_lo>>16);buf[82]=(uchar)(nonce_lo>>8);buf[83]=(uchar)(nonce_lo);
    for(i=0;i<msg_len;i++)buf[84+i]=base_buf[52+i];
    for(i=total;i<136;i++)buf[i]=0;buf[total]|=0x01;buf[135]|=0x80;
    ulong st[25];for(i=0;i<25;i++)st[i]=0UL;
    for(i=0;i<17;i++){ulong lane=0UL;for(b=0;b<8;b++)lane|=((ulong)buf[i*8+b])<<(b*8);st[i]=lane;}
    keccakf(st);
    uchar hash[32];
    for(i=0;i<4;i++){ulong lane=st[i];hash[i*8+0]=(uchar)lane;hash[i*8+1]=(uchar)(lane>>8);hash[i*8+2]=(uchar)(lane>>16);hash[i*8+3]=(uchar)(lane>>24);hash[i*8+4]=(uchar)(lane>>32);hash[i*8+5]=(uchar)(lane>>40);hash[i*8+6]=(uchar)(lane>>48);hash[i*8+7]=(uchar)(lane>>56);}
    bool valid=true;
    for(i=0;i<32;i++){if(hash[i]<target_buf[i])break;if(hash[i]>target_buf[i]){valid=false;break;}}
    if(valid&&atomic_cmpxchg(found_flag,0,1)==0)result[0]=nonce_lo;
}
"""

# ══════════════════════════════════════════════════════════════════════════════
# Backend CUDA (CuPy)
# ══════════════════════════════════════════════════════════════════════════════

cuda_test_kernel  = None
cuda_mine_kernel  = None

def setup_cuda(batch_size):
    global cuda_test_kernel, cuda_mine_kernel
    print(f"  CUDA: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
    mod = cp.RawModule(code=CUDA_SRC, options=('--std=c++11',))
    cuda_test_kernel = mod.get_function('keccak_test')
    cuda_mine_kernel = mod.get_function('mine_kernel')

def verify_keccak_cuda():
    tests = [
        (b"",    "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"),
        (b"abc", "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"),
    ]
    ok = True
    import numpy as np_
    for inp, expected_hex in tests:
        inp_data = inp if inp else b'\x00'
        inp_gpu = cp.frombuffer(inp_data, dtype=cp.uint8)
        out_gpu = cp.zeros(32, dtype=cp.uint8)
        cuda_test_kernel((1,), (1,), (inp_gpu, np_.int32(len(inp)), out_gpu))
        got = bytes(cp.asnumpy(out_gpu))
        tag = f'keccak256({inp!r})'
        if got.hex() == expected_hex:
            print(f"  ✓ {tag} = {got.hex()[:16]}…")
        else:
            print(f"  ✗ {tag}")
            print(f"    Esperado: {expected_hex}")
            print(f"    Obtenido: {got.hex()}")
            ok = False
    return ok

def cuda_batch(challenge_b, miner_b, nonce_hi_b, target_int, msg_b, batch_size):
    import numpy as np_
    base_buf  = challenge_b + miner_b + msg_b
    target_b  = target_int.to_bytes(32, 'big')
    nonce_base = random.randint(0, 2**63)

    base_gpu   = cp.frombuffer(base_buf,   dtype=cp.uint8)
    nhi_gpu    = cp.frombuffer(nonce_hi_b, dtype=cp.uint8)
    target_gpu = cp.frombuffer(target_b,   dtype=cp.uint8)
    result_gpu = cp.zeros(1, dtype=cp.uint64)
    found_gpu  = cp.zeros(1, dtype=cp.int32)

    block = 256
    grid  = (batch_size + block - 1) // block

    cuda_mine_kernel(
        (grid,), (block,),
        (base_gpu, np_.int32(len(base_buf)),
         nhi_gpu, np_.uint64(nonce_base),
         target_gpu, result_gpu, found_gpu)
    )
    cp.cuda.Stream.null.synchronize()

    if int(cp.asnumpy(found_gpu)[0]):
        nonce_lo = int(cp.asnumpy(result_gpu)[0])
        return int.from_bytes(nonce_hi_b, 'big') * (2**64) + nonce_lo
    return None

# ══════════════════════════════════════════════════════════════════════════════
# Backend OpenCL (AMD / Intel)
# ══════════════════════════════════════════════════════════════════════════════

ocl_ctx = ocl_queue = ocl_prog = None

def setup_opencl(batch_size):
    global ocl_ctx, ocl_queue, ocl_prog
    platforms = cl.get_platforms()
    device = None
    for p in platforms:
        gpus = p.get_devices(device_type=cl.device_type.GPU)
        if gpus:
            device = gpus[0]
            break
    if not device:
        device = platforms[0].get_devices()[0]
    print(f"  OpenCL GPU: {device.name.strip()}")
    ocl_ctx   = cl.Context([device])
    ocl_queue = cl.CommandQueue(ocl_ctx)
    import time as _t
    src = f"// ts:{_t.time()}\n" + OPENCL_SRC
    ocl_prog = cl.Program(ocl_ctx, src).build()
    log = ocl_prog.get_build_info(device, cl.program_build_info.LOG)
    if log.strip():
        print(f"  [build log]: {log.strip()[:200]}")

def verify_keccak_opencl():
    tests = [
        (b"",    "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"),
        (b"abc", "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"),
    ]
    mf = cl.mem_flags
    ok = True
    for inp, expected_hex in tests:
        inp_data = inp if inp else b'\x00'
        inp_np = np.frombuffer(inp_data, dtype=np.uint8).copy()
        out_np = np.zeros(32, dtype=np.uint8)
        inp_cl = cl.Buffer(ocl_ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=inp_np)
        out_cl = cl.Buffer(ocl_ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=out_np)
        k = cl.Kernel(ocl_prog, 'keccak_test')
        k.set_args(inp_cl, np.int32(len(inp)), out_cl)
        cl.enqueue_nd_range_kernel(ocl_queue, k, (1,), None)
        ocl_queue.finish()
        cl.enqueue_copy(ocl_queue, out_np, out_cl)
        ocl_queue.finish()
        got = bytes(out_np)
        tag = f'keccak256({inp!r})'
        if got.hex() == expected_hex:
            print(f"  ✓ {tag} = {got.hex()[:16]}…")
        else:
            print(f"  ✗ {tag}\n    Esperado:{expected_hex}\n    Obtenido:{got.hex()}")
            ok = False
    return ok

def opencl_batch(challenge_b, miner_b, nonce_hi_b, target_int, msg_b, batch_size):
    base_buf  = challenge_b + miner_b + msg_b
    target_b  = target_int.to_bytes(32, 'big')
    nonce_base = random.randint(0, 2**63)
    mf = cl.mem_flags
    base_np   = np.frombuffer(base_buf,   dtype=np.uint8).copy()
    nhi_np    = np.frombuffer(nonce_hi_b, dtype=np.uint8).copy()
    target_np = np.frombuffer(target_b,   dtype=np.uint8).copy()
    result_np = np.zeros(1, dtype=np.uint64)
    found_np  = np.zeros(1, dtype=np.int32)
    base_cl   = cl.Buffer(ocl_ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=base_np)
    nhi_cl    = cl.Buffer(ocl_ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=nhi_np)
    tgt_cl    = cl.Buffer(ocl_ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=target_np)
    res_cl    = cl.Buffer(ocl_ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=result_np)
    fnd_cl    = cl.Buffer(ocl_ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=found_np)
    k = cl.Kernel(ocl_prog, 'mine_kernel')
    k.set_args(base_cl, np.int32(len(base_buf)), nhi_cl, np.uint64(nonce_base),
               tgt_cl, res_cl, fnd_cl)
    cl.enqueue_nd_range_kernel(ocl_queue, k, (batch_size,), None)
    ocl_queue.finish()
    cl.enqueue_copy(ocl_queue, found_np, fnd_cl)
    cl.enqueue_copy(ocl_queue, result_np, res_cl)
    ocl_queue.finish()
    if found_np[0]:
        nonce_lo = int(result_np[0])
        return int.from_bytes(nonce_hi_b, 'big') * (2**64) + nonce_lo
    return None

# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def fmt_eth(wei):
    return f"{Web3.from_wei(int(wei), 'ether'):.8f}"

def connect_web3(network):
    for rpc in RPCS[network]:
        try:
            w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={'timeout':10}))
            if w3.is_connected():
                print(f"  RPC: {rpc}")
                return w3
        except Exception:
            continue
    raise ConnectionError("Sin RPC disponible para " + network)

def submit_tx(w3, contract, account, nonce_int, message, gas_limit=None):
    gas_price = w3.eth.gas_price
    tx_params = {
        'from':     account.address,
        'nonce':    w3.eth.get_transaction_count(account.address),
        'gasPrice': gas_price,
    }
    # Auto-estimate gas with 30% safety margin (covers OZ v5 transient storage overhead)
    if gas_limit is None:
        try:
            estimated = contract.functions.mine(nonce_int, message).estimate_gas(tx_params)
            gas_limit = int(estimated * 1.3)
            print(f"  gas estimado: {estimated} → usando {gas_limit}")
        except Exception as e:
            gas_limit = 300_000
            print(f"  [WARN] estimate_gas: {e} → usando {gas_limit}")
    tx_params['gas'] = gas_limit
    tx = contract.functions.mine(nonce_int, message).build_transaction(tx_params)
    signed  = account.sign_transaction(tx)
    tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
    return tx_hash.hex(), receipt

# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='ePoW GPU Miner')
    parser.add_argument('--contract', required=True)
    parser.add_argument('--key',      required=True)
    parser.add_argument('--testnet',  action='store_true')
    parser.add_argument('--message',  default='')
    parser.add_argument('--batch',    type=int, default=4_000_000)
    parser.add_argument('--gas',      type=int, default=160_000)
    args = parser.parse_args()

    print("\n" + "═"*54)
    print("  ePoW GPU Miner")
    print("═"*54)

    msg_bytes = args.message.encode('utf-8')[:280]
    message_str = msg_bytes.decode('utf-8', errors='ignore')
    network = 'baseSepolia' if args.testnet else 'base'

    print(f"\n  Red:     {'Base Sepolia' if args.testnet else 'Base'}")
    print(f"  Contrato:{args.contract}")
    print(f"  Batch:   {args.batch:,} hashes/lanzamiento")
    print(f"  Mensaje: '{message_str}'")

    # Elegir backend
    backend = None
    print("\n[Iniciando GPU…]")

    if HAS_CUDA:
        try:
            setup_cuda(args.batch)
            print("\n[Verificando keccak256 CUDA…]")
            if verify_keccak_cuda():
                backend = 'cuda'
                print("  → Usando CUDA (NVIDIA)")
            else:
                print("  → CUDA keccak incorrecto, probando OpenCL…")
        except Exception as e:
            print(f"  CUDA error: {e}")

    if backend is None and HAS_OPENCL:
        try:
            setup_opencl(args.batch)
            print("\n[Verificando keccak256 OpenCL…]")
            if verify_keccak_opencl():
                backend = 'opencl'
                print("  → Usando OpenCL")
            else:
                print("  → OpenCL keccak incorrecto.")
        except Exception as e:
            print(f"  OpenCL error: {e}")

    if backend is None:
        print("\nERROR: Ningún backend GPU con keccak256 correcto.")
        print("  NVIDIA: pip install cupy-cuda12x")
        print("  AMD/Intel: pip install pyopencl numpy")
        sys.exit(1)

    # Web3
    print("\n[Conectando RPC…]")
    w3 = connect_web3(network)
    account  = Account.from_key(args.key)
    contract = w3.eth.contract(
        address=Web3.to_checksum_address(args.contract), abi=ABI
    )
    balance = w3.eth.get_balance(account.address)
    print(f"  Wallet:  {account.address}")
    print(f"  Balance: {fmt_eth(balance)} ETH")

    if not contract.functions.isRegistered(account.address).call():
        print("\nERROR: No estás registrado. Deposita 0.01 ETH primero.")
        sys.exit(1)

    miner_b   = bytes.fromhex(account.address.lower()[2:])
    nonce_hi  = random.randbytes(24)
    total_hashes = 0
    blocks_found = 0
    start_time   = time.time()
    last_info_t  = 0
    challenge_b  = b'\x00'*32
    target_int   = 0
    bits = pool = reward = 0

    print(f"\n{'─'*54}")
    print("  Minando… (Ctrl+C para parar)")
    print(f"{'─'*54}\n")

    while True:
        now = time.time()
        if now - last_info_t > 15:
            try:
                info        = contract.functions.getMiningInfo().call()
                challenge_b = bytes(info[0])
                target_int  = info[1]
                bits        = info[2]
                pool        = info[4]
                reward      = info[5]
                last_info_t = now
            except Exception as e:
                print(f"\n[WARN] RPC: {e}")
                time.sleep(2)
                continue

        if backend == 'cuda':
            result = cuda_batch(challenge_b, miner_b, nonce_hi, target_int, msg_bytes, args.batch)
        else:
            result = opencl_batch(challenge_b, miner_b, nonce_hi, target_int, msg_bytes, args.batch)

        total_hashes += args.batch
        elapsed = time.time() - start_time
        hr = total_hashes / elapsed
        hr_str = f"{hr/1e6:.1f} MH/s" if hr >= 1e6 else f"{hr/1e3:.1f} kH/s"

        print(f"\r  ⛏  {hr_str:>10}  bits={bits}  pool={fmt_eth(pool)} ETH  "
              f"reward={fmt_eth(reward)} ETH  blocks={blocks_found}",
              end='', flush=True)

        if result is not None:
            nonce_hi = random.randbytes(24)
            last_info_t = 0
            print(f"\n\n  ✦ SOLUCIÓN  nonce={result}")
            try:
                v = contract.functions.verifySolution(result, message_str, account.address).call()
                if not v[0]:
                    reason = "hash no cumple target" if not v[3] else "solución ya usada"
                    print(f"  ✗ Inválida ({reason}), descartando.")
                    continue
            except Exception as e:
                print(f"  [WARN] verify: {e} — enviando igualmente")

            print(f"  → Enviando TX…")
            try:
                gas_arg = args.gas if args.gas != 160_000 else None  # None = auto-estimate
                tx_hash, receipt = submit_tx(w3, contract, account, result, message_str, gas_arg)
                if receipt.status == 1:
                    blocks_found += 1
                    fee = receipt.gasUsed * w3.eth.gas_price
                    print(f"  ✓ Bloque #{blocks_found}! TX:0x{tx_hash}  fee:{fmt_eth(fee)} ETH\n")
                else:
                    print(f"  ✗ TX revertida: 0x{tx_hash}\n")
            except Exception as e:
                print(f"  ✗ TX error: {e}\n")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Minado parado.")
        sys.exit(0)
