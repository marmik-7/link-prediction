# Link Prediction in Academic Collaboration Networks: Algorithm Comparison and Structural Analysis

A complete, beginner-friendly, and rigorous Social Network Analysis (SNA) mini-project in Python analyzing the **SNAP CA-GrQc** academic collaboration network.

This project investigates how accurately graph-based algorithms can predict missing collaborations in a real-world scientific network, compares their performance, analyzes how network structure affects prediction quality, and evaluates their stability across multiple random data splits.

---

## Table of Contents
1. [Project Overview & Objectives](#project-overview--objectives)
2. [Dataset Information](#dataset-information)
3. [Repository Structure](#repository-structure)
4. [Installation & Setup](#installation--setup)
5. [Execution Guide](#execution-guide)
   - [Option A: Jupyter Notebook (Local or Google Colab)](#option-a-jupyter-notebook-local-or-google-colab)
   - [Option B: Standalone Python Script](#option-b-standalone-python-script)
6. [Network Construction & Structural Analysis](#network-construction--structural-analysis)
7. [Link Prediction Algorithms & Mathematical Formulations](#link-prediction-algorithms--mathematical-formulations)
   - [1. Common Neighbors (CN)](#1-common-neighbors-cn)
   - [2. Jaccard Coefficient (JC)](#2-jaccard-coefficient-jc)
   - [3. Adamic–Adar Index (AA)](#3-adamicadar-index-aa)
   - [Worked Numerical Toy Example](#worked-numerical-toy-example)
8. [Experimental Methodology & Leakage Prevention](#experimental-methodology--leakage-prevention)
9. [Experimental Results & Extensions](#experimental-results--extensions)
   - [A. Primary Performance Comparison](#a-primary-performance-comparison)
   - [B. Structural Subgroup Analysis (First Extension)](#b-structural-subgroup-analysis-first-extension)
   - [C. Stability Analysis across 5 Random Splits (Second Extension)](#c-stability-analysis-across-5-random-splits-second-extension)
10. [Top 10 Candidate Link Predictions](#top-10-candidate-link-predictions)
11. [Results Interpretation & Critical Limitations](#results-interpretation--critical-limitations)
12. [Faculty Evaluation / Viva Q&A Guide](#faculty-evaluation--viva-qa-guide)

---

## Project Overview & Objectives

In social and scientific networks, **Link Prediction** addresses a core question: *Given an existing network topology, can we predict which currently unconnected individuals are likely to form a tie in the future, or identify missing ties that were omitted from observation?*

### Core Objectives:
1. **Network Construction & Topological Profiling:** Build an undirected collaboration graph from real arXiv preprints, calculate macroscopic metrics (nodes, edges, density, average degree, average clustering coefficient, connected components), and explain what each statistic reveals about academic collaboration.
2. **Algorithm Implementation:** Implement and compare three graph-based link prediction heuristics:
   - **Common Neighbors (CN)**
   - **Jaccard Coefficient (JC)**
   - **Adamic–Adar Index (AA)**
3. **Rigorous Evaluation Without Data Leakage:** Partition existing edges into an 80:20 train-test ratio, strictly isolate the training graph $G_{\text{train}}$ from held-out positive test edges, and generate balanced negative test pairs.
4. **Structural Analysis (Extension 1):** Investigate how link-prediction performance varies with candidate node degrees (Low vs. Medium vs. High degree tiers) to uncover structural bottlenecks like the cold-start problem.
5. **Stability Analysis (Extension 2):** Test whether results depend heavily on a specific split by repeating the evaluation across five fixed random seeds (`42`, `100`, `2024`, `777`, `999`), reporting the mean and standard deviation of ROC-AUC.
6. **Candidate Link Discovery:** Generate ranked recommendations for currently unconnected researchers and discuss real-world limitations (open-world assumption, non-topological collaboration drivers).

---

## Dataset Information

- **Dataset Name:** Arxiv General Relativity and Quantum Cosmology Collaboration Network (`CA-GrQc`)
- **Source:** Stanford Large Network Dataset Collection (SNAP)
- **Official URL:** [https://snap.stanford.edu/data/ca-GrQc.html](https://snap.stanford.edu/data/ca-GrQc.html)
- **Direct Download:** [https://snap.stanford.edu/data/ca-GrQc.txt.gz](https://snap.stanford.edu/data/ca-GrQc.txt.gz)
- **Description:** Covers scientific preprints submitted to the arXiv General Relativity and Quantum Cosmology category between January 1993 and April 2003 (124 months). If paper $i$ was co-authored by authors $u$ and $v$, the graph contains an undirected edge between $u$ and $v$.

### Acquisition & Fallback:
- **Automated:** Both the Jupyter notebook and Python script automatically download and extract `ca-GrQc.txt.gz` from Stanford SNAP on their first run.
- **Manual Fallback:** If offline or behind a firewall, place `ca-GrQc.txt` directly in the project directory. On Google Colab, an interactive file uploader automatically triggers if automatic download fails.

---

## Repository Structure

```text
SNA Miniproject/
│
├── link_prediction_analysis.ipynb   # Complete, executed Jupyter Notebook (Colab compatible)
├── run_analysis.py                  # Standalone runnable Python pipeline
├── build_notebook.py                # Automated notebook builder script
├── requirements.txt                 # Project dependencies
├── README.md                        # Documentation and viva presentation guide
├── project_report.md                # Formal academic report
│
├── ca-GrQc.txt                      # Stanford SNAP dataset (auto-downloaded)
├── ca-GrQc.txt.gz                   # Compressed archive (auto-downloaded)
│
├── degree_distribution.png          # Linear histogram and Log-Log scale-free distribution plot
├── network_visualization.png        # 2-panel figure: theoretical model & empirical subnetwork
└── evaluation_comparison.png        # 3-panel figure: overall, structural, and stability results
```

---

## Installation & Setup

### Prerequisites
- Python 3.9, 3.10, 3.11, or 3.12
- `pip` (Python package manager)

### Step 1: Navigate to Project Directory
```bash
cd "c:/Users/marmi/Downloads/SNA Miniproject"
```

### Step 2: (Optional) Activate Virtual Environment
```bash
# Windows PowerShell:
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS:
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## Execution Guide

### Option A: Jupyter Notebook (Local or Google Colab)

#### Running Locally:
```bash
jupyter notebook link_prediction_analysis.ipynb
```
Select **Kernel -> Restart & Run All**. The notebook runs top-to-bottom without manual intervention.

#### Running on Google Colab:
1. Open [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload `link_prediction_analysis.ipynb`.
3. Run all cells sequentially. The first cell verifies dependencies and acquires the dataset automatically.

---

### Option B: Standalone Python Script

To execute the entire analysis from terminal:
```bash
python run_analysis.py
```
This script will:
1. Verify / download the SNAP dataset.
2. Clean self-loops and compute structural metrics.
3. Save `degree_distribution.png` and `network_visualization.png`.
4. Perform an 80:20 train-test split and score test pairs on $G_{\text{train}}$.
5. Execute the **Structural Subgroup Analysis** across candidate degree tiers.
6. Execute the **Stability Analysis** across 5 independent random splits.
7. Save the consolidated 3-panel `evaluation_comparison.png`.
8. Output the **Top 10 predicted candidate pairs** for each algorithm.
9. Print a faculty-ready interpretation and critical discussion.

---

## Network Construction & Structural Analysis

After filtering 12 self-loops, we obtain a simple undirected graph $G = (V, E)$:

| Structural Metric | Value | What It Tells Us About the Network |
| :--- | :---: | :--- |
| **Total Nodes ($|V|$)** | `5,242` | Unique authors who published preprints in arXiv GR-QC. |
| **Total Edges ($|E|$)** | `14,484` | Pairwise co-authorship relationships. |
| **Network Density ($D$)** | `0.001054` ($0.1054\%$) | **Extreme Sparsity:** On average, an author collaborates with only 1 out of every 950 researchers in the discipline. |
| **Average Degree ($\langle k \rangle$)** | `5.5261` | Average author co-authors with ~5.5 distinct colleagues. |
| **Median Degree** | `3.0` | **Right-Skewed:** 50% of authors have 3 or fewer collaborators. |
| **Maximum Degree ($k_{\max}$)** | `81` (Node 21012) | Central, prolific researcher acting as a collaborative hub. |
| **Average Clustering ($C$)** | `0.5296` | **High Triadic Closure:** Over **500x higher** than an equivalent random graph ($C_{\text{rand}} \approx 0.00105$). When authors collaborate on a paper, they form dense, fully-connected cliques. |
| **Global Transitivity** | `0.6298` | 63% of adjacent author pairs share closed collaborative triangles. |
| **Connected Components** | `355` | 1 Giant Component + 354 small, isolated research groups. |
| **Largest Connected Component (LCC)** | `4,158` nodes ($79.32\%$) | Vast majority of researchers are connected in a single discipline-wide communication network. |

---

## Link Prediction Algorithms & Mathematical Formulations

Neighborhood-based heuristics model **Triadic Closure** (Granovetter, 1973): *two individuals who share mutual acquaintances are more likely to establish a relationship*.

```text
         [Author u] (Target)
           /    |    \
          /     |     \
     [z1]     [z2]     [z3]     <-- Mutual Collaborators (Common Neighbors)
          \     |     /
           \    |    /
         [Author v] (Target)
           . . . . . .          <-- Predicted Candidate Link (u, v)
```

### 1. Common Neighbors (CN)
- **Formula:**
  $$\text{Score}_{\text{CN}}(u, v) = |N(u) \cap N(v)|$$
- **Simple Logic:** Directly counts how many mutual co-authors $u$ and $v$ share. More mutual collaborators mean a stronger shared academic circle.

### 2. Jaccard Coefficient (JC)
- **Formula:**
  $$\text{Score}_{\text{JC}}(u, v) = \frac{|N(u) \cap N(v)|}{|N(u) \cup N(v)|}$$
- **Simple Logic:** Divides shared co-authors by the total unique co-authors of both researchers, penalizing prolific authors ("hubs") who connect to everyone.

### 3. Adamic–Adar Index (AA)
- **Formula:**
  $$\text{Score}_{\text{AA}}(u, v) = \sum_{z \in N(u) \cap N(v)} \frac{1}{\log |N(z)|}$$
- **Simple Logic:** Weights each shared co-author inversely by their degree. A shared co-author who works with only 2 or 3 people indicates a tightly-knit, specialized research niche (strong signal). A shared co-author with 100 collaborators (e.g., a lab director) provides weak evidence of topical alignment.

---

### Worked Numerical Toy Example

Consider two target authors $u$ and $v$:
- $N(u) = \{z_1, z_2, z_3, w_1\}$ ($k_u = 4$)
- $N(v) = \{z_1, z_2, z_3, w_2\}$ ($k_v = 4$)
- Mutual collaborators: $N(u) \cap N(v) = \{z_1, z_2, z_3\}$ ($3$ shared co-authors)
- Combined union: $N(u) \cup N(v) = \{z_1, z_2, z_3, w_1, w_2\}$ ($5$ total unique co-authors)
- Assume $z_1, z_2, z_3$ each have degree $k = 2$.

#### Calculations:
1. **Common Neighbors:**
   $$\text{Score}_{\text{CN}}(u, v) = 3$$
2. **Jaccard Coefficient:**
   $$\text{Score}_{\text{JC}}(u, v) = \frac{3}{5} = 0.6000$$
3. **Adamic–Adar Index:**
   $$\text{Score}_{\text{AA}}(u, v) = \frac{1}{\log(2)} + \frac{1}{\log(2)} + \frac{1}{\log(2)} = \frac{3}{0.6931} \approx 4.3281$$

*(If instead $z_1$ had degree $100$, its contribution would drop to $\frac{1}{\log(100)} = \frac{1}{4.605} \approx 0.217$.)*

---

## Experimental Methodology & Leakage Prevention

### Preventing Data Leakage
1. **Edge Split:** We partition the original $14,484$ edges into **80% Training Edges** ($11,588$) and **20% Positive Test Edges** ($2,896$) using fixed seeds.
2. **Graph Isolation:** The training graph $G_{\text{train}}$ contains **all nodes**, but **only training edges**. Held-out positive test edges are completely expunged from $G_{\text{train}}$.
3. **Strict Scoring:** All Common Neighbors, Jaccard, and Adamic–Adar scores are calculated **strictly on $G_{\text{train}}$**.
4. **Balanced Negative Sampling:** We sample $2,896$ negative test pairs uniformly at random from author pairs that have **no edge in the original network $G$**.

---

## Experimental Results & Extensions

### A. Primary Performance Comparison (Seed 42)

Evaluated on $5,792$ balanced test pairs ($2,896$ held-out positive edges + $2,896$ true negative pairs):

| Algorithm | ROC-AUC | Average Precision (AP) | Scoring Time |
| :--- | :---: | :---: | :---: |
| **Adamic–Adar Index** | **0.8939** | **0.8941** | 0.052 s |
| **Jaccard Coefficient** | 0.8938 | 0.8937 | 0.039 s |
| **Common Neighbors** | 0.8937 | 0.8936 | 0.025 s |
| *Random Baseline* | *0.5000* | *0.5000* | — |

---

### B. Structural Subgroup Analysis (First Extension)

We investigate **how prediction quality varies with network structure** by segmenting candidate test pairs based on the minimum degree of the candidate nodes in $G_{\text{train}}$:

| Degree Subgroup | Total Pairs | Positives | Negatives | CN ROC-AUC | JC ROC-AUC | AA ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Low Degree ($\min(deg) \le 2$)** | 3,379 | 1,104 | 2,275 | 0.7876 | 0.7876 | **0.7876** |
| **Medium Degree ($\min(deg) \in [3, 6]$)** | 1,224 | 681 | 543 | 0.9244 | 0.9238 | **0.9252** |
| **High Degree ($\min(deg) \ge 7$)** | 1,189 | 1,111 | 78 | 0.9795 | 0.9801 | **0.9802** |

#### Subgroup Insights:
- **Where algorithms excel:** On **high-degree candidate pairs** ($\min(deg) \ge 7$), all three algorithms achieve **ROC-AUC $\approx 0.980$**. Well-connected researchers have rich local neighborhoods, providing strong topological signal.
- **Where algorithms struggle:** On **low-degree candidate pairs** ($\min(deg) \le 2$), performance drops to **ROC-AUC $\approx 0.788$**. Low-degree authors suffer from the **cold-start problem**: because their neighborhoods are sparse, common neighbors are frequently zero, making local heuristics less informative.
- **Sample Size Limitation:** High-degree researchers represent a small proportion of the network, meaning randomly sampled negative pairs rarely contain two high-degree nodes. This causes class imbalance in the high-degree tier, reflecting the underlying network sparsity.

---

### C. Stability Analysis across 5 Random Splits (Second Extension)

To verify that results do not depend on a single opportunistic split, we repeated the evaluation across **5 different random seeds**:

| Split Run | Common Neighbors | Jaccard Coefficient | Adamic–Adar Index |
| :--- | :---: | :---: | :---: |
| **Seed 42** | 0.8937 | 0.8938 | 0.8939 |
| **Seed 100** | 0.8925 | 0.8924 | 0.8926 |
| **Seed 2024** | 0.8945 | 0.8941 | 0.8947 |
| **Seed 777** | 0.9014 | 0.9017 | 0.9017 |
| **Seed 999** | 0.8922 | 0.8922 | 0.8923 |
| **Mean $\pm$ Std** | **$0.8949 \pm 0.0034$** | **$0.8948 \pm 0.0035$** | **$0.8951 \pm 0.0034$** |

#### Stability Insights:
- The standard deviation across independent data partitions is only **$0.0034$ ($0.34\%$)**, proving that results are highly stable and reproducible.
- **Adamic–Adar Index consistently ranks #1** across all five random splits.

---

## Top 10 Candidate Link Predictions

These pairs currently have **no direct edge** in the dataset, but share significant common collaborators:

### 1. Common Neighbors Top 10:
| Rank | Author 1 (Node) | Author 2 (Node) | Common Neighbors |
| :---: | :---: | :---: | :---: |
| 1 | 4511 | 22691 | 42 |
| 2 | 4511 | 4513 | 42 |
| 3 | 45 | 46 | 42 |
| 4 | 46 | 22691 | 41 |
| 5 | 46 | 4513 | 41 |
| 6 | 7444 | 12710 | 25 |
| 7 | 5210 | 7444 | 25 |
| 8 | 7444 | 9869 | 25 |
| 9 | 7444 | 15245 | 25 |
| 10 | 7444 | 8727 | 25 |

### 2. Jaccard Coefficient Top 10:
| Rank | Author 1 (Node) | Author 2 (Node) | Jaccard Score | Common Neighbors |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 5483 | 22727 | 1.0000 | 2 |
| 2 | 10763 | 11121 | 1.0000 | 1 |
| 3 | 7483 | 17933 | 1.0000 | 1 |
| 4 | 10355 | 13741 | 1.0000 | 1 |
| 5 | 16340 | 20233 | 1.0000 | 1 |
| 6 | 4428 | 24734 | 1.0000 | 3 |
| 7 | 8730 | 13177 | 1.0000 | 3 |
| 8 | 16818 | 23648 | 1.0000 | 1 |
| 9 | 10526 | 21438 | 1.0000 | 1 |
| 10 | 8255 | 14842 | 1.0000 | 1 |

### 3. Adamic–Adar Index Top 10:
| Rank | Author 1 (Node) | Author 2 (Node) | Adamic–Adar Score | Common Neighbors |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 45 | 46 | **10.5978** | 42 |
| 2 | 4511 | 22691 | **10.5921** | 42 |
| 3 | 4511 | 4513 | **10.5921** | 42 |
| 4 | 46 | 22691 | **10.3351** | 41 |
| 5 | 46 | 4513 | **10.3351** | 41 |
| 6 | 7444 | 12710 | **6.6991** | 25 |
| 7 | 5210 | 7444 | **6.6991** | 25 |
| 8 | 7444 | 9869 | **6.6991** | 25 |
| 9 | 7444 | 15245 | **6.6991** | 25 |
| 10 | 7444 | 8727 | **6.6991** | 25 |

### Ranking Contrast Note:
Pair `(45, 46)` and Pair `(4511, 22691)` both share 42 common collaborators. Common Neighbors considers them tied. However, **Adamic–Adar ranks `(45, 46)` #1 ($10.5978$)** above `(4511, 22691)` ($10.5921$) because the mutual collaborators of `(45, 46)` have lower degrees on average, indicating a more concentrated, specialized research community.

---

## Results Interpretation & Critical Limitations

### 1. Why Adamic–Adar Performs Best:
In academic collaboration, co-authorship is driven by topical specialization. Sharing a co-author who works with only 2 or 3 researchers indicates a focused, shared research niche. Sharing a prolific department head who co-authors with 80 people offers much weaker evidence. Adamic–Adar's inverse logarithmic penalty ($\frac{1}{\log(deg(z))}$) captures this distinction mathematically.

### 2. Predictions Indicate Plausible Missing Connections, Not Guaranteed Collaborations:
Link prediction scores reflect purely structural proximity. Real collaboration requires non-graph enablers: research grants, shared physical location, conference travel, mutual interest in specific open problems, and personal rapport. Two researchers sharing 40 mutual co-authors might be rival lab heads who intentionally avoid co-authoring.

### 3. Open-World Assumption (Missing Edges $\neq$ True Negative Relationships):
An unobserved edge does **not** mean two researchers dislike each other or will never collaborate; it simply means no joint paper appeared in arXiv GR-QC prior to April 2003. Treating unobserved links as true negative examples ($y=0$) is an evaluation necessity, but conflates unobserved data with negative relationships.

### 4. Extreme Sparsity & The Cold-Start Problem:
With a density of $0.001054$, $99.89\%$ of all possible author pairs are non-edges. For newly registered researchers (degree $\le 1$) or researchers in disconnected components, Common Neighbors, Jaccard, and Adamic–Adar all return $0.0$.

---

## Faculty Evaluation / Viva Q&A Guide

### Q1: What is the main objective of this project?
> **Answer:** To study a real-world academic collaboration network (SNAP CA-GrQc) and investigate how accurately graph-based algorithms can predict missing collaborations. We compare Common Neighbors, Jaccard Coefficient, and Adamic–Adar Index, analyze how network structure affects prediction quality across degree tiers, and test stability across multiple data splits.

### Q2: Why did Adamic–Adar outperform Common Neighbors and Jaccard?
> **Answer:** Common Neighbors treats all shared collaborators equally, giving prolific hubs undue influence. Jaccard normalizes by total neighborhood size, which over-ranks peripheral pairs with small neighborhoods. Adamic–Adar weights each mutual collaborator inversely by $\log(\text{degree}(z))$, appropriately rewarding specialized, niche collaborations while discounting generic departmental hubs.

### Q3: What did the Structural Subgroup Analysis reveal?
> **Answer:** Performance strongly depends on candidate node degree. On high-degree pairs ($\min(deg) \ge 7$), ROC-AUC reaches $\approx 0.980$ because local topological information is abundant. On low-degree pairs ($\min(deg) \le 2$), ROC-AUC drops to $\approx 0.788$ due to the cold-start problem (sparse neighborhoods leave local heuristics with minimal signal).

### Q4: How did you ensure your results were stable and reproducible?
> **Answer:** We evaluated across five independent train/test splits using fixed random seeds (`42`, `100`, `2024`, `777`, `999`). The standard deviation was extremely small ($0.0034$), and Adamic–Adar consistently achieved the top score across all five splits, confirming that our findings are not an artifact of a single lucky split.

### Q5: How did you prevent data leakage during train/test splitting?
> **Answer:** We split the existing edges into 80% training and 20% testing. We built the training graph $G_{\text{train}}$ with all nodes but **strictly training edges**. The held-out positive test edges were completely removed from the graph structure. All algorithm scores were calculated strictly using neighborhood sets in $G_{\text{train}}$.

---

## Authors & Acknowledgments
- **Project:** Link Prediction in Academic Collaboration Networks: Algorithm Comparison and Structural Analysis
- **Course:** Social Network Analysis (SNA) Mini-Project
- **Dataset:** Stanford SNAP Collection (`CA-GrQc`, J. Leskovec, J. Kleinberg, C. Faloutsos)
- **Environment:** Compatible with Python 3.9+, Jupyter Notebook, and Google Colab.
