# スコアリングとランキング

Laurus は Lexical 検索に BM25、Vector 検索に距離ベースの類似度、そしてハイブリッド検索ではこの 2 つを統合する設定可能なフュージョンアルゴリズムを使用します。本ページでは各スコアリング経路と、公開 API から介入する方法を説明します。

## Lexical スコアリング

### BM25（デフォルト）

BM25 は Lexical 検索のスコアリング関数です。単語頻度（term frequency）とドキュメント長正規化のバランスを取ります。

```text
score = IDF * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (doc_len / avg_doc_len)))
```

各パラメータ:

- **tf** — ドキュメント内の単語頻度。
- **IDF** — 逆文書頻度（全ドキュメントに対する単語の希少度）。
- **k1** — 単語頻度の飽和パラメータ。Laurus は **1.2** を使用。
- **b** — ドキュメント長正規化の係数。Laurus は **0.75** を使用。
- **doc_len / avg_doc_len** — ドキュメント長と平均ドキュメント長の比率。`doc_len` はトークン数ではなく **position** の数です —— アナライザーが別のトークンにスタックする同義語（`position_increment = 0`）はそのトークンの position を共有し、長さに加算されません。Lucene の `discountOverlaps` と同じ挙動です。

`(k1, b)` の値は現在実装デフォルトに固定です。Lucene / Elasticsearch のデフォルトと同じため、BM25 スコアはチューニングの直感に関してそれらのエンジンと直接比較できます。

クオート済み・未クオートを問わず、アナライザーが 1 つの位置に複数の代替語（同義語）を積む値は、独立したタームのスコアを合算するのではなく、1 つのブレンドされたタームとしてスコア付けされます。そのため、すべての代替語を含んでいるからといって文書のスコアが不当に高くなることはありません。詳細は[同義語を使った検索](../concepts/analysis.md#同義語を使った検索)を参照してください。各代替語は、Lucene の `SynonymQuery` と同じく、その位置のトークンのブーストの最大値に対する自分のブーストの比で、出現に重みを付けます（Issue #1704、[同義語展開](../concepts/analysis.md#同義語展開)）。

ワイルドカード・プレフィックス・正規表現クエリのスコアは BM25 ではなく、どのマッチもクエリのブーストの値です。ファジークエリは近い順のタームをスコアの対象にし、近いタームほど高くなります。[ワイルドカード・プレフィックス・正規表現クエリのマッチとスコア](../concepts/search/lexical_search.md#ワイルドカードプレフィックス正規表現クエリのマッチとスコア)と[FuzzyQuery](../concepts/search/lexical_search.md#fuzzyquery) を参照してください。

`Must` 句も `Should` 句も無い `BooleanQuery`（filter だけ、または除外だけ）は、boost にかかわらず、どのマッチにもスコア 0 を付けます（Issue #1744。[BooleanQuery](../concepts/search/lexical_search.md#booleanquery) を参照）。

`ConstantScoreQuery`、または `^=` を付けた DSL の句（`title:rust^=2`）は、包むクエリのすべてのマッチに、クエリ自身のスコアの代わりにブーストのスコアを付けます（Issue #580）。フィールドのブーストでは変わりません。`+clause^=0` は、`Filter` の句と同じく、スコアに何も足さずに句を必須にします。[ConstantScoreQuery](../concepts/search/lexical_search.md#constantscorequery) と[定数スコア](../concepts/query_dsl.md#定数スコア)を参照してください。

### フィールドブースト

フィールドごとのスコア乗数は専用のスコアリング構造体ではなく、検索リクエスト上で設定します。

```rust
use laurus::SearchRequestBuilder;

let request = SearchRequestBuilder::new()
    .query_dsl("rust programming")
    .add_field_boost("title", 2.0) // title のマッチはスコア 2 倍
    .add_field_boost("body", 1.0)  // body のマッチはスコア 1 倍（デフォルト）
    .limit(10)
    .build();
```

ブーストはそのフィールドにマッチした BM25 スコア寄与に乗算されます。`1.0` は無効化と同じです。クエリで指定されたフィールド（またはスキーマの既定検索フィールド）にのみ適用されます。例外は `CombinedFields` の[マルチフィールドクエリ](#マルチフィールドクエリ)で、ブーストはスコアの乗数ではなく、BM25F の内側の重みになります。

ブーストは有限で `0` 以上でなければなりません（Lucene と同じく `-0.0` は拒否されます）。`Engine::search` は、それ以外のブーストを `InvalidArgument` で拒否します（Issue #1540）。DSL の `^` や `with_boost` で付けるクエリ自体のブーストも同じで、検索はデータによらず、フィルタが何も一致しない場合もそれを検査します（Issue #1550。[ブースト](../concepts/query_dsl.md#ブースト)を参照）。以前は、負のブーストでスコアが負になり、そのヒットが消えていました。ブースト `0` では、一致した文書が lexical スコア `0` で残ります。ただし `CombinedFields` のマルチフィールドクエリは、今どおりブースト `0` を拒否します。ハイブリッド検索では、そのヒットも[フュージョン](#ハイブリッド検索フュージョン)に加わります。RRF は順位を付け、`WeightedSum` はスコアがすべて等しいリストを `1.0` に正規化します。

gRPC / HTTP 経由では同じ設定が `SearchRequest.field_boosts`（`map<string, float>`）として公開されます。[gRPC API → SearchRequest](../laurus-server/grpc_api.md#searchrequest-フィールド) を参照してください。

### マルチフィールドクエリ

`MultiFieldQuery` は、1 つのターム（`TermQuery` と同じく解析しない）を複数のフィールドから検索します。フィールドごとにブーストを指定できます。フィールドの組み合わせ方は `MultiFieldQueryType` で決まります。

| 種類 | マッチ | スコア |
| :--- | :--- | :--- |
| `BestFields`（デフォルト） | いずれかのフィールド | 最良のフィールドの BM25 スコア + `tie_breaker` × 他にマッチしたフィールドのスコア（Elasticsearch の `best_fields`） |
| `MostFields` | すべてのフィールド | 各フィールドの BM25 スコアの合計（Elasticsearch の `most_fields`） |
| `CombinedFields` | いずれかのフィールド | BM25F: 複数のフィールドを連結した 1 つのフィールドとしてスコア付けする（Elasticsearch の `combined_fields`、Lucene の `CombinedFieldQuery`） |

`tie_breaker`（デフォルト 0）は 0 から 1 の間でなければなりません。0 は最良のフィールドのスコアだけを残し、1 はマッチしたすべてのフィールドのスコアを合計します。`tie_breaker` がこの範囲の外にあるか `NaN` のクエリは、種類によらず、検索で `InvalidArgument` により拒否されます（Issue #1570）。

`BestFields` と `MostFields` は、各フィールドをそのフィールド自身の統計でスコア付けします。あるフィールドで珍しいタームはそのフィールドで IDF が高くなるため、同じテキストでも、どのフィールドに入ったかでスコアが変わります。`CombinedFields` は統計をブレンドし、各ドキュメントを次の値の BM25 で 1 回だけスコア付けします。

```text
tf          = Σ w_f · tf_f                     （各フィールドでのドキュメントの単語頻度）
doc_len     = Σ w_f · len_f                    （タームを含むかどうかに関係なく、すべてのフィールド）
avg_doc_len = Σ w_f · avg_len_f · doc_count_f / max(doc_count_f)
df          = max(df_f)                        （IDF 用）
```

`w_f` はフィールドのブーストです。BM25F の内側の重みとして働き、`2.0` は、フィールドのスコアを 2 倍にするのではなく、そのフィールドのテキストを 2 回索引したものとして数えます。ブーストは有限で `0.0` より大きい値でなければならず、それ以外の値では検索が `InvalidArgument` を返します。Lucene と Elasticsearch は `1.0` 未満のブーストを拒否しますが、Laurus は受け付けます。

`TermQuery` と同じく、文書頻度はインデックス全体の値を使います。一方、複数セグメントのインデックスでは、平均長は各セグメント自身の値を使います。`GeoNearestQuery` か `Geo3dNearestQuery` を含むクエリはインデックス全体に対して検索するので、インデックス全体の平均長を使います。

```rust
use laurus::lexical::query::advanced_query::{MultiFieldQuery, MultiFieldQueryType};

let query = MultiFieldQuery::new("smith".to_string())
    .add_field("first_name".to_string(), 1.0)
    .add_field("last_name".to_string(), 1.0)
    .query_type(MultiFieldQueryType::CombinedFields);
```

## Vector スコアリング

Vector 検索は距離ベースの類似度で結果をランク付けします。距離メトリックはベクトルインデックス（HNSW / Flat / IVF）のフィールドごとに設定します。

| メトリック | 距離 `d` | スコア | スコアの範囲 | 適した用途 |
| :--- | :--- | :--- | :--- | :--- |
| `Cosine` | 1 − コサイン類似度（デフォルト） | コサイン類似度。負なら `0` | 0〜1 | 正規化済みテキスト埋め込み |
| `Euclidean` | L2 距離 | `1 / (1 + d)` | 0〜1 | 空間データ・事前正規化済みデータ |
| `Manhattan` | L1 距離 | `1 / (1 + d)` | 0〜1 | 疎な特徴ベクトル |
| `DotProduct` | 符号反転した内積 | 内積。負なら `0` | 0 以上 | 内積で学習した埋め込み（正規化の有無を問わない） |
| `Angular` | 角度距離（ラジアン） | `1 − d / π` | 0〜1 | 方向の類似度 |

距離は類似度スコア（「高いほど良い」）に変換され、Lexical 結果と Vector 結果のいずれにおいてもこの規約が保たれます。下記のフュージョンアルゴリズムはこの前提に依存します。vector の `min_score` は、このスコアと比べます。`0.5` を指定すると、`Euclidean` のフィールドでは距離 1 以内の文書が、`DotProduct` のフィールドでは内積 0.5 以上の文書が残ります。

距離が違っても、スコアが同じになることがあります。負のコサイン類似度と負の内積は、すべて `0` です。スコアが同じ結果は、距離の近い順、次に文書 ID の順に並ぶので、ベクトルの大きさによらず、最も近い文書が返ります（Issue #2081）。クエリベクトルが複数あるときは、最も近いクエリベクトルとの距離で比べます。

メトリックが違うと、スコアの尺度も距離の尺度も違います。メトリックの違うフィールドをまたぐ検索では、その差を重みで補ってください。スコアが同じ文書のうち、メトリックの違うものどうしの順は決まっていますが、どちらが近いかは表しません。フィールドを指定しないクエリベクトルは、すべてのフィールドのスコアを、`base_weight` を掛けずに比べるので、内積の大きい `DotProduct` のフィールドがほかのフィールドより上に来ます。フィールドごとの重みを付けるには、フィールドを指定してください。

## ハイブリッド検索フュージョン

検索リクエストが Lexical 句と Vector 句の両方を持つ場合、2 つの結果リストをマージする必要があります。Laurus は [`FusionAlgorithm`](api_reference.md#fusionalgorithm) で 2 種類のフュージョンアルゴリズムを公開しています。

### RRF（Reciprocal Rank Fusion）

RRF は生のスコアではなく**ランク**を統合することでスコア正規化を完全に回避します。

```text
rrf_score(doc) = Σ 1 / (k + rank_i(doc))
```

合計はドキュメントが含まれる各結果リストにわたって取ります（`rank_i` は 1 始まり）。`k` パラメータ（デフォルト **60.0**）は分布を平滑化します — 値が大きいほど上位ランクの結果の貢献が薄まります。各項が `(0, 1]` に収まるように、`k` は有限で `0` 以上でなければなりません。`Engine::search` は、それ以外の `k` を `InvalidArgument` で拒否します（Issue #1540）。

```rust
use laurus::{FusionAlgorithm, SearchRequestBuilder};

let request = SearchRequestBuilder::new()
    .query_dsl("title:rust text_vec:\"systems programming\"")
    .fusion_algorithm(FusionAlgorithm::RRF { k: 60.0 })
    .build();
```

### WeightedSum

`WeightedSum` は各リストのスコアを個別に min-max 正規化したうえで、重み付き線形結合を取ります。

```text
norm(score)  = (score - min) / (max - min)
final(doc)   = lexical_weight * norm(lexical_score(doc))
             + vector_weight  * norm(vector_score(doc))
```

```rust
use laurus::{FusionAlgorithm, SearchRequestBuilder};

let request = SearchRequestBuilder::new()
    .query_dsl("title:rust text_vec:\"systems programming\"")
    .fusion_algorithm(FusionAlgorithm::WeightedSum {
        lexical_weight: 0.6,
        vector_weight: 0.4,
    })
    .build();
```

スコアがすべて等しいリストは `1.0` に正規化されます。最終スコアが同じ文書は、vector の結果での順位の順（vector の結果に無い文書は後）、次に文書 ID の順に並びます。重みを掛けたスコアはそのまま足し、重みの合計では割りません。各重みは `[0.0, 1.0]` の範囲で、少なくとも一方が `0` より大きくなければなりません。`Engine::search` は、それ以外の重みを `InvalidArgument` で拒否します（Issue #1540）。以前は `[0.0, 1.0]` にクランプしていました。順位を変えるのは重みの比だけなので、この範囲でどの比も表せます。特定の重みを設定する理由がない場合は RRF を選んでください — パラメータが少なく、リスト間のスケール差にも頑健です。

## 関連項目

- [API リファレンス → `FusionAlgorithm`](api_reference.md#fusionalgorithm) — バリアントのシグネチャ
- [ハイブリッド検索](../concepts/search/hybrid_search.md) — どのフュージョンを選ぶかの目安
- [Vector 検索](../concepts/search/vector_search.md) — 距離メトリックのトレードオフ
