# [2nd Place] Santa 2025 解法（日本語版）

## TL;DR

- 最終スコア : **68.800801749630**
- 重要アイデア : 高密度な初期解と巨大近傍探索

---

## 1. 全体パイプライン

大まかには次の流れである。

1. **初期解**: 密度が高く周期構造を持つ初期解を作成
2. **巨大近傍**: 全体を少し緩めた後、木を複数配置し直し、全体を締める

巨大近傍は Beam Search (BS) と Iterated Local Search (ILS) の2種類の探索方法と組み合わせて用いた。
また巨大近傍内での探索部分では Simulated Annealing (SA) を用いた。

---

## 3. 初期解

### 3.1 ねらい

`score_N = L_N^2/N` なので、特に大きい `N` では

- 中心では高密度な周期構造
- 境界付近で隙間を埋めるように微調整

という形が強くなりがちである。
そこで、**まず高さ（=正方形一辺）を固定して**、周期タイルで **横幅を詰める**初期化を作る。

### 3.2 敷き詰め方

既存解から `L_N` を求め、

```text
height = L_N - ε   (ε = 1e-2)
```

とする。
つまり「現行より 0.01 だけ低い高さで、同じ N 本を詰め直せないか」を狙う。


以下は、このタイル初期解から切り出した配置の例（`N=100`）である。

![Height-constrained tiling initial solution (N=100)](assets/tile_N100.png)

---

## 5. 巨近傍（破壊→空ける→置く→締める）

局所解から抜けるための主手段である。
一回の適用は次の 4 ステップである。

1. **remove**: 局所的に k 本削除
2. **loose**: target 周りに空間を空ける（残りを押しのける）
3. **place**: target 近傍に k 本置き直す
4. **tighten**: 通常の SA で全体を締める

初期状態

![step1](assets/neigh_step1.png)

木を削除

![step2](assets/neigh_step2.png)

スペースを空ける

![step3](assets/neigh_step3.png)

木を置き直す

![step4](assets/neigh_step4.png)

全体を再収縮

![step5](assets/neigh_step5.png)

### 5.1 remove: 破壊中心の選び方と削除対象

木の削除本数 `k` は毎回ランダムに決める。

$$
k \sim \mathrm{Uniform}\left(1, \ldots, \min\left(\frac{N+1}{2}, 4\right)\right)
$$

まず「どこを壊すか」を決めるために target point をサンプリングする。  
現行実装では、木の向きが無秩序な領域ほど選ばれやすいようにしている。
さらに 10% の確率で四隅も直接サンプルして、端の構造破壊も混ぜる。

削除対象は「target に近い木を上から k 本」ではなく、近接グラフ上の BFS 風乱択で木を k 本選択し削除している。
これにより局所的にまとまった空間を作りやすくなる。

### 5.2 loose: スペース確保

新しい木を置くスペースを作るため、削除後の `N-k` 本を短時間だけ最適化する。

1. 現在の bounding square を少し拡大  
2. 拡大後 square の外にはみ出す遷移を禁止  
3. target から各木を遠ざける目的で SA を回す

目的関数は次の通り。

$$
\max \sum_i \mathrm{dist}\left(\mathrm{centroid}(tree_i), \text{target\_point}\right)
$$

ここは「最終解を作る」フェーズではなく「空間を空ける」フェーズなので、比較的短く雑に回す。

### 5.3 place: 木の置き直し

空いた領域に `k` 本を再配置する。  
単純な再サンプルだけだと衝突で失敗しやすいため、次の2段階に分ける。

1. target 近傍に 1 本置く（最大試行回数あり）
2. その木を初期値に MCMC で姿勢候補を大量サンプル

初期1本は概ね次の分布で生成する。

$$
\begin{cases}
x \sim \mathcal{N}(x^\ast, \sigma^2) \\
y \sim \mathcal{N}(y^\ast, \sigma^2) \\
\theta \sim \mathrm{Uniform}(0, 2\pi)
\end{cases}
$$

得られた候補集合から「互いに衝突しない `k` 本」を選ぶ：

- `k <= 4`: clique 探索
- `k >= 5`: OR-Tools CP-SAT で独立集合を解く

### 5.4 tighten: 全体の再収縮

最後に通常の SA を当てて、緩めた配置全体を再収縮する。

- 目的: bounding square の一辺 `L_N` を縮める
- 時間: `N * 100ms * duration_mul` 程度

この tighten を入れることで、「局所再配置で広がっただけ」の状態を防ぎ、改善解として回収しやすくなる。

### 5.5 1サイクルのまとめ

要するに giant neighborhood の 1 サイクルは:

1. 無秩序領域を中心に壊す
2. いったん空間を作る
3. MCMC 候補から衝突なし組を選んで埋める
4. 全体を締める

であり、通常の単木近傍 SA では越えにくい局所構造を定期的に作り変えるのが狙い。

---

## 6. BS

大近傍は強い反面、当たり外れが大きい。
そこで「良い状態を複数残して伸ばす」BS にする。

### 6.1 1ターンの流れ

- 各ノードから大近傍を複数生成（並列）
- 全候補をまとめてスコア順にソート
- **似すぎる解を落としつつ**上位 `K` 個を残す

擬似コード（`K=beam_width`, `D=beam_depth`）:

```text
beam = dedup(sort(seed_nodes))[:K]

for turn in 1..=D:
  cands = beam * (beam_width/K)
  cands = large_neighborhood(cands)
  beam  = dedup(sort(beam + cands))[:K]

return best(beam)
```

### 6.2 dedup（多様性維持）

「ほぼ同じ解」を残すと beam が実質 1 本になる。
そこで、木集合同士の **ボトルネック距離**で類似判定し、近いものは落とす。

- 平行移動・90度回転・左右反転は同一視
- 「距離しきい値以内に完全マッチングできるか」を最大流で判定

---

## 7. ILS

Beam が「幅広く良いものを残す」なら、ILS は「1個を長く掘る」探索である。

### 7.1 1イテレーションの流れ

- kick: 現在解 `ils` に `large_neighborhood` を1回当てる。`Err` ならやり直し、かつ `ils` とボトルネック距離で「近すぎる」解なら引き直す。
- hill-climb: kick 後の解に `large_neighborhood`（短時間版）を繰り返し、改善したら採用・非改善ならカウント。非改善回数が `no_improve_limit` に達したら停止。
- long-SA: 通常 SA を長めに1回実行し、**改善したときだけ**採用する。
- その後に `best` 更新、ILS の受理判定、必要ならリセットを行う。

擬似コード:

```text
best_trees = init
best_score = score(init)
ils_trees  = init
ils_score  = best_score
iter = 0

while True:
  # kick（似すぎる/失敗なら再試行）
  while True:
    kicked = large_neighborhood(ils_trees, duration_mul=1.0)
    if kicked is Err:
      continue
    if not similar_by_bottleneck(ils_trees, kicked):
      break

  current_trees = kicked
  current_score = score(current_trees)

  # hill-climb（非改善 no_improve_limit 回で終了）
  not_improved_count = 0
  while True:
    cand = large_neighborhood(current_trees, duration_mul=hc_duration_mul)
    if cand is Err:
      continue

    cand_score = score(cand)
    if cand_score < current_score:
      current_trees = cand
      current_score = cand_score
      not_improved_count = 0
    else:
      not_improved_count += 1
      if not_improved_count >= no_improve_limit:
        break

  # long-SA（改善時のみ採用）
  sa_trees  = long_sa_single(current_trees, duration=N*100ms)
  sa_score  = score(sa_trees)
  if sa_score < current_score:
    current_trees = sa_trees
    current_score = sa_score

  # best更新
  if current_score < best_score:
    best_trees = current_trees
    best_score = current_score

  # ILS受理判定
  T_ils = cooler_temperature(iter)
  Δ = current_score - ils_score
  accepted = (Δ <= 0) or (rand() < exp(-Δ / T_ils))
  if accepted:
    ils_trees = current_trees
    ils_score = current_score

  # リセット判定（constant/coolingでルールが異なる）
  if should_reset(ils_score, best_score, iter):
    ils_trees = best_trees
    ils_score = best_score

  iter += 1
```

### 7.2 受理とリセット

受理判定は焼きなまし型で、悪化も温度 `T_ils` に応じて許容する。

$$
\Delta = \text{current\_score} - \text{ils\_score}
$$

$$
\text{accept if } \Delta \le 0,\quad
\text{otherwise accept with probability } \exp\left(-\frac{\Delta}{T_{\mathrm{ils}}}\right)
$$

- `constant`: `T_ils` を一定に保つ。`Δ_reset = ils_score - best_score (>0)` のとき、次式の確率で best へリセットする（`Δ_reset <= 0` ならリセットしない）。

$$
p_{\mathrm{reset}}
= \min\left(1,\ \text{reset\_prob}\cdot\left(\frac{\Delta_{\mathrm{reset}}}{T_{\mathrm{ils}}}\right)^2\right)
$$

- `cooling`: `S = cooling_steps` として、`T_ils` は周期ごとに

$$
T_{\mathrm{ils}}(iter) = T_{\mathrm{high}} \left(\frac{T_{\mathrm{low}}}{T_{\mathrm{high}}}\right)^{\frac{iter \bmod S}{S-1}}
$$

で指数冷却する。さらに `reset_solution = true` のとき、`(iter + 1) \bmod S = 0` の周期終端で best にリセットする。

---

## 8. 衝突判定

焼きなましの内側では衝突判定が最も重くなりやすいため、AABB による枝刈りを多段で入れ、最後だけ厳密な辺交差判定を行う設計にしている。

### 8.1 データ表現

- 木1本を 12 本の辺として扱い、各辺の `(x_0, y_0, x_1, y_1)` を `f64` の SoA で保持する。
- 1木全体の AABB（`min_x, max_x, min_y, max_y`）と、各辺の AABB を事前計算して持つ。
- 木配列側も AABB をチャンク化して保持し、AVX2 で 4 本ずつ同時判定できる形にしている。

### 8.2 3段階の枝刈り

判定は次の順で行う。

1. **木全体AABB vs 木全体AABB**  
   動かした木と既存木群の AABB を先に比較し、重ならない木を一気に除外する。
2. **辺AABB vs 木全体AABB**  
   残った木に対し、動かした木の各辺 AABB が相手木全体 AABB と重なるかを確認する。
3. **辺AABB vs 辺AABB**  
   さらに残った候補について、辺同士の AABB を比較し、交差し得る辺ペアだけを残す。

この3段階を通らない候補は厳密判定に進まないため、ほとんどのケースを軽い比較だけで落とせる。

### 8.3 最終の厳密判定

最後に残った辺ペアに対してのみ、線分交差判定を実行する。  
交差判定は外積符号の条件

$$
\mathrm{cross}(\overrightarrow{ab}, \overrightarrow{ac}) \cdot \mathrm{cross}(\overrightarrow{ab}, \overrightarrow{ad}) \le 0,\quad
\mathrm{cross}(\overrightarrow{cd}, \overrightarrow{ca}) \cdot \mathrm{cross}(\overrightarrow{cd}, \overrightarrow{cb}) \le 0
$$

を用いる実装であり、ここも AVX2 で 4 本まとめて評価している。  
1ペアでも交差が見つかれば衝突ありとして近傍を棄却する。

---

## 9. その他
- 巨大近傍内では解の高さが初期解の高さを超えないように制約を入れながら loose/tighten を行う場合もある。

---

## 10. 学び

- 大きい N は「まず周期構造に乗せる」だけで探索が一気に楽になる。
- 大近傍は必須。ただし制御（Beam/ILS）がないと破壊がノイズになりやすい。
- “どこを壊すか” は効く。向きの無秩序度は実装簡単で強かった。
