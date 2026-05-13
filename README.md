# ePoW GPU Worker

> **⚠️ Experimental project.** Part of the [ePoW](https://epow-code.github.io/ePoW-Website/) experiment — on-chain Proof of Work mining on Base L2.

GPU miner for ePoW. Automatically finds valid PoW hashes and submits them on-chain. No MetaMask, no browser — runs from the terminal and signs transactions directly with your private key.

Supports **NVIDIA** (CUDA via CuPy) and **AMD / Intel** (OpenCL) GPUs.

---

## Requirements

- Python 3.10+
- An NVIDIA, AMD, or Intel GPU
- A wallet with at least **0.01 ETH on Base** (registration fee + gas)
- Already registered on [https://epow-code.github.io/ePoW-Website/](https://epow-code.github.io/ePoW-Website/)

---

## Installation

### 1. Install Python dependencies

```bash
pip install web3 python-dotenv
```

### 2. Install GPU backend

**NVIDIA (CUDA) — recommended:**
```bash
# Check your CUDA version first: nvidia-smi
pip install cupy-cuda12x   # CUDA 12.x  (RTX 30/40 series)
pip install cupy-cuda13x   # CUDA 13.x  (latest drivers)
pip install cupy-cuda11x   # CUDA 11.x  (older cards)
```

**AMD / Intel (OpenCL):**
```bash
pip install pyopencl numpy
```

The miner auto-detects which backend is available and verifies keccak256 correctness before mining. If the GPU produces wrong hashes it will report the error and refuse to mine.

---

## Usage

### Register first

Before mining you must deposit **0.01 ETH on Base** at:
**[https://epow-code.github.io/ePoW-Website/](https://epow-code.github.io/ePoW-Website/)**

This registers your wallet and seeds the reward pool. You only need to do it once.

### Run the miner

```bash
# Base mainnet:
python gpu_miner.py \
  --contract 0x59236aEc9FEeb8cdF50A616D15ef7574D6943123 \
  --key 0xYOUR_PRIVATE_KEY

# Base Sepolia (testnet):
python gpu_miner.py \
  --contract 0x59236aEc9FEeb8cdF50A616D15ef7574D6943123 \
  --key 0xYOUR_PRIVATE_KEY \
  --testnet
```

### All options

| Flag | Default | Description |
|------|---------|-------------|
| `--contract` | required | ePoW contract address |
| `--key` | required | Private key of your registered wallet |
| `--testnet` | off | Use Base Sepolia instead of Base mainnet |
| `--message` | `""` | Message to embed in each block (max 280 chars) |
| `--batch` | `4000000` | Hashes per GPU launch (increase for faster cards) |
| `--gas` | auto | Gas limit override (default: auto-estimate) |

### Example with message

```bash
python gpu_miner.py \
  --contract 0x59236aEc9FEeb8cdF50A616D15ef7574D6943123 \
  --key 0xYOUR_PRIVATE_KEY \
  --message "mined with RTX 4060 Ti"
```

---

## How it works

### Mining loop

1. Fetches the current `challenge`, `target` and `bits` from the contract every 15 seconds
2. Each GPU batch generates millions of keccak256 hashes:
   ```
   hash = keccak256(challenge ‖ miner_address ‖ nonce ‖ message)
   ```
3. If `uint256(hash) <= miningTarget` → solution found
4. The solution is verified off-chain via `verifySolution()` before sending
5. Transaction is signed locally and submitted — no MetaMask needed

### Difficulty

The contract adjusts difficulty every 2,016 blocks (Bitcoin-style). At launch (32 bits) an RTX 4060 Ti finds a block roughly every 3 hours. As the network grows and difficulty stabilizes around 28 bits, blocks come every ~10 minutes per GPU.

### Reward

Each block found pays ETH directly from the reward pool to your wallet:

| Difficulty | Pool % per block |
|------------|-----------------|
| 32 bits    | ~0.002%         |
| 36 bits    | ~0.024%         |
| 40 bits    | ~0.39%          |
| 44 bits    | ~6.25%          |
| 48 bits+   | up to 100%      |

Rewards grow as difficulty rises — early mining builds the pool for later.

---

## Security

- Your private key is passed via `--key` and never leaves your machine
- Transactions are signed locally with `eth_account` — no third-party RPC has access to your key
- Consider using a dedicated mining wallet, not your main wallet

---

## Contract

**ePoW on Base mainnet:**
[`0x59236aEc9FEeb8cdF50A616D15ef7574D6943123`](https://basescan.org/address/0x59236aEc9FEeb8cdF50A616D15ef7574D6943123)

---

## Disclaimer

This is an experiment. Mining rewards depend on pool size and network participation. Gas fees on Base are very low (typically < $0.01 per submission) but are not zero. Always use a dedicated wallet with only the funds needed.
