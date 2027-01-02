# APIリファレンス

このページでは、Laurusの最も重要な型とメソッドのクイックリファレンスを提供します。完全な詳細については、Rustdocを生成してください。

```bash
cargo doc --open
```

## Engine

すべてのインデキシングと検索操作を統合する中心的なコーディネーターです。

| メソッド | 説明 |
| :--- | :--- |
| `Engine::builder(storage, schema)` | `EngineBuilder` を作成 |
| `engine.put_document(id, doc).await?` | ドキュメントのUpsert（IDが存在する場合は置き換え） |
| `engine.add_document(id, doc).await?` | ドキュメントをチャンクとして追加（複数のチャンクが同一IDを共有可能） |
| `engine.put_documents(docs).await?` | `(id, doc)` ペアのバッチ Upsert — WAL fsync はバッチごとに 1 回（[バッチインジェスト](persistence.md#バッチインジェスト) 参照） |
| `engine.add_documents(docs).await?` | `(id, doc)` ペアのバッチチャンク追加 — 耐久性・エラー意味論は `put_documents` と同一 |
| `engine.delete_documents(id).await?` | 外部IDによるすべてのドキュメント/チャンクの削除 |
| `engine.get_documents(id).await?` | 外部IDによるすべてのドキュメント/チャンクの取得 |
| `engine.search(request).await?` | 検索リクエストの実行 |
| `engine.suggest(request)?` | 文字列の単語ごとに、Text フィールドのタームからスペルの修正候補を提案（[スペル修正](spelling_correction.md#文字列の修正候補)参照） |
| `engine.suggest_phrase(request)?` | 文字列全体の修正候補を、shingle のフィールドの言語モデルで点を付けて提案（[句の修正候補](spelling_correction.md#句の修正候補)参照） |
| `engine.commit().await?` | 保留中のすべての変更をストレージにフラッシュ |
| `engine.flush_wal()?` | full commit なしで WAL を durable 化（[WAL 耐久性ポリシー](persistence.md#wal-耐久性ポリシー)参照） |
| `engine.add_field(name, field_option).await?` | 稼働中のエンジンにフィールドを動的に追加 |
| `engine.delete_field(name).await?` | 稼働中のエンジンからフィールドを動的に削除 |
| `engine.schema()` | 現在のスキーマへの参照を取得 |
| `engine.stats()?` | インデックス統計の取得 |
| `engine.query_cache_limits()` | `Engine` を構築したときの `QueryCacheLimits` を取得 |
| `engine.write_stop_reason()` | WAL への追記の後に書き込みが失敗した（または panic した）ために、エンジンが書き込みの受け付けを止めた理由。止まっていなければ `None`（[失敗した書き込み](persistence.md#失敗した書き込み)を参照） |

> **`put_document` と `add_document` の違い:** `put_document` はUpsertを実行します。同じ外部IDのドキュメントが既に存在する場合、削除して置き換えます。`add_document` は常に追加し、複数のドキュメントチャンクが同じ外部IDを共有できます。詳細は [Schema & Fields -- ドキュメントのインデキシング](../concepts/schema_and_fields.md#ドキュメントのインデクシング) を参照してください。
>
> **バッチ形式:** `put_documents` / `add_documents` は `(id, doc)` ペアを入力順に逐次適用します（1 回の `put_documents` バッチ内で重複した ID は逐次 put と同じくデデュープされ、最後の出現が勝ちます）。適用できないドキュメントに遭遇すると fail-fast で `LaurusError::BatchIngest { failed_index, failed_id, applied, .. }` を返します。バッチロールバックはありません: 適用済みドキュメントは WAL と NRT バッファに残るため、バッチ（またはその suffix）の再試行は冪等です。耐久性の詳細は[バッチインジェスト](persistence.md#バッチインジェスト)を参照してください。

### EngineBuilder

| メソッド | 説明 |
| :--- | :--- |
| `EngineBuilder::new(storage, schema)` | StorageとSchemaでBuilderを作成 |
| `.analyzer(Arc<dyn Analyzer>)` | テキストAnalyzerを設定（デフォルト: `StandardAnalyzer`） |
| `.embedder(Arc<dyn Embedder>)` | ベクトルEmbedderを設定（オプション） |
| `.wal_sync_policy(policy)` | WAL 耐久性ポリシーを設定（デフォルト: `WalSyncPolicy::PerRecord`。[WAL 耐久性ポリシー](persistence.md#wal-耐久性ポリシー)参照） |
| `.query_cache_limits(limits)` | 検索が共有するキャッシュのメモリの上限を設定（デフォルト: `QueryCacheLimits::default()`、語 512 MiB・filter 128 MiB。[クエリのキャッシュの上限](engine.md#クエリのキャッシュの上限)参照） |
| `.build().await?` | `Engine` を構築 |

## Schema

ドキュメント構造を定義します。

| メソッド | 説明 |
| :--- | :--- |
| `Schema::builder()` | `SchemaBuilder` を作成 |

### SchemaBuilder

| メソッド | 説明 |
| :--- | :--- |
| `.add_text_field(name, TextOption)` | 全文検索フィールドを追加（`TextOption::multi_valued = true` で文字列配列対応。`TextOption::position_increment_gap`（デフォルト `100`）はフレーズクエリが要素をまたがないように要素間で読み飛ばす位置数） |
| `.add_integer_field(name, IntegerOption)` | 整数フィールドを追加（`IntegerOption::multi_valued = true` で多値配列対応） |
| `.add_float_field(name, FloatOption)` | 浮動小数点フィールドを追加（`FloatOption::multi_valued = true` で多値配列対応） |
| `.add_boolean_field(name, BooleanOption)` | 真偽値フィールドを追加（`BooleanOption::multi_valued = true` で真偽値配列対応） |
| `.add_datetime_field(name, DateTimeOption)` | 日時フィールドを追加（`DateTimeOption::multi_valued = true` で時刻配列対応） |
| `.add_geo_field(name, GeoOption)` | 2D 地理（緯度/経度）フィールドを追加（`GeoOption::multi_valued = true` でポイント配列対応） |
| `.add_geo3d_field(name, Geo3dOption)` | 3D ECEF 直交座標系の点フィールド（x, y, z メートル単位）を追加（`Geo3dOption::multi_valued = true` でポイント配列対応） |
| `.add_bytes_field(name, BytesOption)` | バイナリフィールドを追加（`BytesOption::multi_valued = true` でバイト列配列対応。`Bytes` はそもそもインデックスされないため、これは保存時の形と取り込み時の許容個数を変えるだけ） |
| `.add_hnsw_field(name, HnswOption)` | HNSWベクトルフィールドを追加 |
| `.add_flat_field(name, FlatOption)` | Flatベクトルフィールドを追加 |
| `.add_ivf_field(name, IvfOption)` | IVFベクトルフィールドを追加 |
| `.add_multi_vector_field(name, MultiVectorOption)` | MultiVector フィールドを追加。late interaction の再採点に使う文書ごとのトークンベクトルで、検索対象ではない。`.storage(MultiVectorStorage)` でトークンベクトルのディスク上の要素種別を指定できる（`F32` がデフォルトで正確、`F16` は2倍小さい、`Int8` は約4倍小さいが非可逆、`Binary` は32倍小さく劣化も大きい。`Cosine` のみ）。`.pool_factor(u32)` は各文書のトークンベクトルを約 `1 / pool_factor` に減らす（デフォルト 1、すべて保存） |
| `.add_default_field(name)` | デフォルト検索フィールドを設定 |
| `.add_analyzer(name, AnalyzerDefinition)` | カスタム Analyzer パイプラインを登録。組み込み Analyzer 用に予約された名前（`standard`、`keyword`、`english`、`simple`、`noop`）を使うと `.build()` は panic し、`.try_build()` はエラーを返す。ほかの方法で作った `Schema`（`Schema::from_toml` など）は `Schema::validate_for_create` で検査する |
| `.add_embedder(name, EmbedderDefinition)` | Embedder 定義を登録 |
| `.dynamic_field_policy(DynamicFieldPolicy)` | 未宣言フィールドのポリシー（`Strict` / `Dynamic` / `Ignore`）を設定 |
| `.build()` | `Schema` を構築 |

上記のどの `add_*_field` メソッドも `_`（`_id` を除く）で始まるフィールド名と `:` を含むフィールド名をそのまま受け付けるが、実際に拒否されるのは `Schema::validate_for_create` による検査の時点のみ — ここでは `.build()` / `.try_build()`、`Schema::from_toml` など別経路で作った `Schema` の場合はインデックス作成時。`:` を含む名前は、スキーマにあるときもセグメントに記録されているときも、`EngineBuilder::build` が拒否する。詳細は[フィールド命名規則](../laurus-cli/schema_format.md#フィールド命名規則)を参照。

## Document

名前付きフィールド値のコレクションです。

| メソッド | 説明 |
| :--- | :--- |
| `Document::builder()` | `DocumentBuilder` を作成 |
| `doc.get(name)` | 名前でフィールド値を取得 |
| `doc.has_field(name)` | フィールドが存在するか確認 |
| `doc.field_names()` | すべてのフィールド名を取得 |

### DocumentBuilder

| メソッド | 説明 |
| :--- | :--- |
| `.add_field(name, DataValue)` | 任意の `DataValue` を追加 |
| `.add_text(name, value)` | テキストフィールドを追加 |
| `.add_integer(name, value)` | 単一値の整数フィールドを追加 |
| `.add_float(name, value)` | 単一値の浮動小数点フィールドを追加 |
| `.add_boolean(name, value)` | 真偽値フィールドを追加 |
| `.add_datetime(name, value)` | 日時フィールドを追加 |
| `.add_vector(name, vec)` | 事前計算済みベクトルを追加 |
| `.add_geo(name, lat, lon)` | 2D 地理ポイントを追加 |
| `.add_geo_ecef(name, x, y, z)` | 3D ECEF 直交座標系の点（メートル単位）を追加 |
| `.add_int64_array(name, values)` | 多値整数フィールドを追加 |
| `.add_float64_array(name, values)` | 多値浮動小数点フィールドを追加 |
| `.add_geo_array(name, points)` | 多値 2D 地理フィールドを追加（`Vec<GeoPoint>`） |
| `.add_geo_ecef_array(name, points)` | 多値 3D ECEF フィールドを追加（`Vec<GeoEcefPoint>`） |
| `.add_datetime_array(name, values)` | 多値日時フィールドを追加（`Vec<DateTime<Utc>>`） |
| `.add_bool_array(name, values)` | 多値真偽値フィールドを追加（`Vec<bool>`） |
| `.add_text_array(name, values)` | 多値テキストフィールドを追加（`Vec<String>`） |
| `.add_bytes(name, data)` | バイナリデータを追加 |
| `.add_bytes_array(name, values)` | 多値バイナリフィールドを追加（`Vec<(Vec<u8>, Option<String>)>`。各要素が独自の任意 MIME タイプを持つ） |
| `.add_vector_array(name, vectors)` | MultiVector フィールドのトークンベクトルを追加（`Vec<Vec<f32>>`） |
| `.build()` | `Document` を構築 |

## Search

### SearchRequestBuilder

| メソッド | 説明 |
| :--- | :--- |
| `SearchRequestBuilder::new()` | 新しいBuilderを作成 |
| `.query_dsl(dsl)` | 統合DSLクエリ文字列を設定（検索時にパース）。一緒に設定した `.vector_query(..)` は DSL のベクトル部分に追加され、`.lexical_query(..)` は無視される |
| `.lexical_query(query)` | Lexical検索クエリを設定（`LexicalSearchQuery`） |
| `.vector_query(query)` | Vector検索クエリを設定（`VectorSearchQuery`） |
| `.filter_query(query)` | プレフィルタクエリを設定 |
| `.fusion_algorithm(algo)` | フュージョンアルゴリズムを設定（デフォルト: RRF）。パラメータは渡した値のまま持ち、範囲外なら検索は `InvalidArgument` で失敗する（[FusionAlgorithm](#fusionalgorithm) を参照） |
| `.limit(n)` | 最大結果数（デフォルト: 10） |
| `.offset(n)` | N件スキップ（デフォルト: 0） |
| `.add_field_boost(field, boost)` | Lexical検索のフィールドブーストを追加。`field` がスキーマの lexical フィールド（または `_id`）でないとき、または `boost` が有限でないか `0` 未満（`-0.0` を含む）のとき、検索は `InvalidArgument` で失敗する |
| `.lexical_min_score(f32)` | Lexical検索の最小スコアしきい値。有限でなければ、検索は `InvalidArgument` で失敗する |
| `.lexical_timeout_ms(u64)` | Lexical検索のタイムアウト（ミリ秒） |
| `.lexical_parallel(bool)` | Lexical検索の並列実行を有効化 |
| `.sort_by(SortField)` | Lexical検索のソート順を設定。`SortField::Score`（既定）、`SortField::Field { name, order }`、`SortField::Distance { field, center, order }` のどれか（[距離によるソート](../concepts/search/lexical_search.md#距離によるソート)）。無いフィールド、保存しないフィールド、点やベクトルのフィールドは `InvalidArgument` で失敗する。Vector の部分がある検索は、`Score` 以外だと `InvalidArgument` で失敗する |
| `.distance(field, center)` | 各 hit の距離をメートルで返す。`Geo` フィールドは `GeoPoint` から、`Geo3d` フィールドは `GeoEcefPoint` から測る。どの種類の検索でも使える |
| `.highlight(fields)` | これらの保存済みテキストフィールドに対するハイライトを要求（[ハイライト](./highlighting.md)） |
| `.highlight_config(HighlightConfig)` | ハイライトに使うタグ・フラグメント・`require_field_match` の設定を指定 |
| `.vector_score_mode(VectorScoreMode)` | Vector検索のスコア結合モードを設定 |
| `.vector_min_score(f32)` | Vector検索の最小類似度しきい値。有限でなければ、検索は `InvalidArgument` で失敗する |
| `.vector_rerank_factor(usize)` | Vector検索の Stage 2 rerank の widening 係数を設定 |
| `.vector_ef_search(usize)` | この検索での HNSW の `ef_search` 候補リストサイズを上書き |
| `.vector_fields(Vec<FieldSelector>)` | フィールドを指定していないクエリベクトルの検索対象をこれらのフィールドに絞る（クエリベクトル自身のフィールド指定が優先） |
| `.vector_overfetch(f32)` | フィールドごとのベクトル候補の overfetch 係数を設定（既定 `2.0`、`<= 1.0` で無効） |
| `.rescore(RescoreOptions)` | 1段目の上位候補を late interaction で並べ替える（[late interaction による再採点](../concepts/search/vector_search.md#late-interaction-による再採点rescore)） |
| `.group_by(GroupBy)` | 順位付けした hit をフィールド値でグループ化する。`limit` と `offset` はグループの数を数える（[検索結果のグループ化](../concepts/search/result_grouping.md)） |
| `.spell_correction(SpellCorrection)` | 見つかったドキュメントが少ないとき、クエリ文字列のスペルを修正する（[SpellCorrection](#spellcorrection)） |
| `.allow_partial_results(bool)` | 検索が時間の上限で切れたとき、`DeadlineExceeded` で失敗せずに、集めた hit を `SearchResponse::partial` と `partial_reason` の印付きで返す（既定 `false`。[部分の結果](engine.md#部分の結果) を参照） |
| `.build()` | `SearchRequest` を構築 |

### VectorSearchRequestBuilder

| メソッド | 説明 |
| :--- | :--- |
| `VectorSearchRequestBuilder::new()` | 新しいBuilderを作成 |
| `.add_text(field, text)` | フィールドのテキストクエリを追加 |
| `.add_vector(field, vector)` | 事前計算済みクエリベクトルを追加 |
| `.add_bytes(field, bytes, mime)` | バイナリペイロードを追加（マルチモーダル用） |
| `.limit(n)` | 最大結果数 |
| `.score_mode(VectorScoreMode)` | スコア結合モード（WeightedSum、MaxSim） |
| `.min_score(f32)` | 最小類似度しきい値。有限でなければ、検索は `InvalidArgument` で失敗する |
| `.field(name)` | 検索を特定のフィールドに制限 |
| `.build()` | リクエストを構築 |

`QueryPayload` と `QueryVector` の `weight` は、有限で `0` 以上でなければなりません（`-0.0` は拒否されます）。それ以外の値では、検索は `InvalidArgument` で失敗します（Issue #1552。[ウェイト](../concepts/search/vector_search.md#ウェイト)を参照）。`QueryVector` の `vector` の成分は、すべて有限でなければなりません。`QueryPayload` に対してエンベダーが返すベクトルの成分も同じで、埋め込んだ時点で検査します。それ以外では、検索は `InvalidArgument` で失敗します（Issue #1573。[VectorSearchRequestBuilder](../concepts/search/vector_search.md#vectorsearchrequestbuilder)を参照）。`QueryVector` の `vector` と、`QueryPayload` に対してエンベダーが返すベクトルは、検索の対象のすべてのフィールド（`fields`、payload のフィールド、`VectorSearchParams::fields` が選ぶフィールド）と同じ次元でなければならず、それ以外では、検索は `InvalidArgument` で失敗します（Issue #1575。[フィールドルーティング](../concepts/search/vector_search.md#フィールドルーティング)を参照）。

### SearchResult

| フィールド | 型 | 説明 |
| :--- | :--- | :--- |
| `id` | `String` | 外部ドキュメントID |
| `score` | `f32` | 関連度スコア（再採点した結果では late interaction のスコア） |
| `distance` | `Option<f64>` | `.distance()` か距離によるソートを指定したときの、ドキュメントの最も近い点までの距離（メートル）。指定しないときと、点の無いドキュメントでは `None` |
| `document` | `Option<Document>` | ドキュメント内容（ロードされた場合） |
| `highlights` | `HashMap<String, Vec<String>>` | `.highlight()` で要求したフィールドごとのハイライト済みフラグメント。未要求またはマッチなしの場合は空（[ハイライト](./highlighting.md)） |
| `group_key` | `Option<DataValue>` | `.group_by()` を指定したとき、この結果のグループが共有する値。グループ化しない検索と、値のない hit では `None`（[検索結果のグループ化](../concepts/search/result_grouping.md)） |
| `inner_hits` | `Vec<SearchResult>` | `.group_by()` を指定したとき、グループの 2 番目以降の hit（順位の順）。グループ化しない検索では空 |

### FusionAlgorithm

| バリアント | 説明 |
| :--- | :--- |
| `RRF { k: f64 }` | Reciprocal Rank Fusion（デフォルト k=60.0）。`k` は有限で `0` 以上 |
| `WeightedSum { lexical_weight, vector_weight }` | min-max 正規化したスコアの線形結合。各重みは `0.0..=1.0` で、少なくとも一方が `0` より大きい |

`Engine::search` は、それ以外の値を、ハイブリッド部分のない要求でも `InvalidArgument` で拒否します（Issue #1540）。以前は重みを `0.0..=1.0` に丸めていました。

### RescoreOptions

| 項目 | 説明 |
| :--- | :--- |
| `RescoreOptions::late_interaction(field, query_vectors)` | MultiVector フィールドに対して、クエリのトークンベクトル（`Vec<Vector>`）で late interaction（MaxSim）の再採点を行う |
| `RescoreOptions::late_interaction_text(field, text)` | 同上。クエリをテキストで渡し、フィールドのトークン単位の Embedder が埋め込む |
| `.window_size(n)` | 再採点する1段目の上位候補の件数（デフォルト `100`、上限は `RescoreOptions::MAX_WINDOW_SIZE` = `10,000`） |
| `Rescorer::LateInteraction { field, query }` | コンストラクタが作る再採点方法。`query` は `LateInteractionQuery::Vectors(Vec<Vector>)` か `LateInteractionQuery::Text(String)`。どちらの enum も `#[non_exhaustive]` |

### GroupBy

| 項目 | 説明 |
| :--- | :--- |
| `GroupBy::new(field)` | `field` でグループ化する。`_id` か、単一値で保存され `doc_values` が有効な `Text`・`Integer`・`Float`・`Boolean`・`DateTime` のフィールド（[グループ化に使えるフィールド](../concepts/search/result_grouping.md#グループ化に使えるフィールド)） |
| `.group_size(n)` | 1 グループに残す hit の数。返る結果を含む（デフォルト `1`、上限は `GroupBy::MAX_GROUP_SIZE` = `100`） |
| `GroupBy::MAX_CANDIDATES` | `10,000`。グループ化した検索が順位付けする候補の最大数で、受け付ける `offset + limit` の上限 |

### SuggestRequest

`engine.suggest` の要求（[文字列の修正候補](spelling_correction.md#文字列の修正候補)）。

| 項目 | 説明 |
| :--- | :--- |
| `SuggestRequest::new(field, text)` | `text` を `field` のアナライザーで解析し、トークンごとに `field` のタームから修正候補を提案 |
| `.num_sug(n)` | トークンごとの修正候補の最大数（既定 `5`、1 以上） |
| `.suggest_mode(mode)` | トークンが修正候補を受けるとき。`SuggestMode::WhenNotInIndex`（既定）、`MorePopular`、`Always` |
| `.max_edits(n)`、`.min_prefix(n)`、`.max_inspections(n)`、`.accuracy(f)`、`.threshold_frequency(f)`、`.min_query_length(n)`、`.max_query_length(n)`、`.max_query_frequency(f)`、`.comparator(c)`、`.string_distance(d)` | 同じ既定値の、`DirectSpellChecker` の設定（[設定](spelling_correction.md#設定)） |
| `SuggestResponse::tokens` | トークンごとに 1 つの `TermSuggestions`。`token`、`start_offset` と `end_offset`（文字列の中の UTF-8 のバイトの位置）、`words`（良い順の `SuggestWord`）を持つ |

### PhraseSuggestRequest

`engine.suggest_phrase` の要求（[句の修正候補](spelling_correction.md#句の修正候補)）。

| 項目 | 説明 |
| :--- | :--- |
| `PhraseSuggestRequest::new(field, text)` | `text` 全体を `field` のアナライザーで解析し、shingle で解析した `field` のタームから修正候補を提案 |
| `.size(n)` | 修正候補の最大数（既定 `5`、`1`〜`PhraseSuggestRequest::MAX_SIZE` = `100`） |
| `.gram_size(n)` | 点を付ける n-gram の最大の長さ（既定はフィールドの shingle フィルターの `max_shingle_size`、無ければ `1`） |
| `.real_word_error_likelihood(f)`、`.confidence(f)`、`.max_errors(f)` | 元の単語を残したときの channel の点（既定 `0.95`）、修正候補が上回るべき元の文字列の点の倍率（既定 `1.0`）、変える単語の最大数（1 以上なら数、1 未満なら割合。既定 `0.5`） |
| `.separator(s)`、`.token_limit(n)` | n-gram の単語をつなぐ文字列（既定 `" "`）と、修正候補を返さない単語の数（既定 `10`、1〜1000） |
| `.smoothing(s)` | `Smoothing::StupidBackoff { discount }`（既定、`0.4`）、`Laplace { alpha }`、`LinearInterpolation { trigram_lambda, bigram_lambda, unigram_lambda }` |
| `.readings(b)` | 読みを記録するフィールドで、各単語に同じ読みの語も候補に出す（[読みの候補](spelling_correction.md#読みの候補)。既定 `false`） |
| `.highlight(pre, post)` | `highlighted` で、変えた単語の連なりごとに囲む |
| `.num_sug(n)`、`.suggest_mode(mode)`、`.max_edits(n)`、`.min_prefix(n)`、`.max_inspections(n)`、`.accuracy(f)`、`.threshold_frequency(f)`、`.min_query_length(n)`、`.max_query_length(n)`、`.max_query_frequency(f)`、`.comparator(c)`、`.string_distance(d)` | 候補を出す `DirectSpellChecker` の設定。`SuggestRequest` と同じだが、`comparator` の既定は `Score` |
| `PhraseSuggestResponse::suggestions` | 良い順の `PhraseSuggestion`。`text`、`highlighted`、`score` を持つ |

### SpellCorrection

見つかったドキュメントが少ないとき、クエリのスペルを修正する検索の option（[検索の中のスペル修正](spelling_correction.md#検索の中のスペル修正)）。

| 項目 | 説明 |
| :--- | :--- |
| `SpellCorrection::new()` | 10 件未満で修正候補を求め、検索結果は置き換えず、collation を 1 つ試し、単語ごとに修正候補 1 つ、スペルチェッカーは既定の設定 |
| `.field(name)` | フィールドの無い単語を調べるフィールド（既定はスキーマの最初のデフォルトのフィールド） |
| `.suggest_below(n)` | 検索の件数が `n` 未満のとき修正候補を求める（既定 `10`） |
| `.replace_below(n)` | 検索の件数が `n` 未満で、collation でドキュメントが見つかったとき、最初の collation の検索結果を返す（既定 `0` で、置き換えない） |
| `.max_collations(n)` | 返す collation の数の上限。どれもドキュメントを見つけたもの（既定 `1`） |
| `.max_collation_tries(n)` | 修正候補の組み合わせを、よい順にいくつ取り出して試すか（既定 `1`。エンジンの `QueryLimits::max_collation_tries` 以下） |
| `.break_words(b)`、`.combine_words(b)` | 語をターム 2 つに分ける候補と、隣り合う 2 語を 1 つにつなぐ候補も出す（[語の分割と結合](spelling_correction.md#語の分割と結合)。既定はどちらも `false`） |
| `.language_model(CollationLanguageModel::new(field))` | 試す collation を、shingle のフィールド `field` の n-gram のモデルで並べる（[言語モデルの順](spelling_correction.md#言語モデルの順)。既定は Solr の順）。`CollationLanguageModel` は `.smoothing(s)`、`.real_word_error_likelihood(p)`、`.max_errors(m)`（既定はすべての単語）、`.gram_size(n)`、`.separator(s)`、`.confidence(c)`（既定は制限なし、`readings` のときは `1`）を持つ |
| `.readings(b)` | 各単語に同じ読みの語も修正候補に出す。言語モデルと、読みを記録するフィールドが要る（[読みの候補](spelling_correction.md#読みの候補)。既定 `false`） |
| `.num_sug(n)`、`.suggest_mode(mode)`、`.max_edits(n)`、`.min_prefix(n)`、`.max_inspections(n)`、`.accuracy(f)`、`.threshold_frequency(f)`、`.min_query_length(n)`、`.max_query_length(n)`、`.max_query_frequency(f)`、`.comparator(c)`、`.string_distance(d)` | `SuggestRequest` と同じ。ただし `num_sug` の既定は `1` |
| `SearchResponse::spell_correction` | 要求がスペル修正を求めたときの `SpellCorrectionResult`。`suggestions`（単語ごとの `TermSuggestions`。クエリ文字列の中のバイトのオフセットを持つ）、`collations`（見つかった collation ごとの `Collation`。よい順で、`query`、`total_hits`、単語ごとの `Correction` からなる `corrections` を持つ）、`replaced` を持つ |

## クエリタイプ（Lexical）

| クエリ | 説明 | 例 |
| :--- | :--- | :--- |
| `TermQuery::new(field, term)` | 完全一致 | `TermQuery::new("body", "rust")` |
| `PhraseQuery::new(field, terms)` | フレーズ一致 | `PhraseQuery::new("body", vec!["machine".into(), "learning".into()])` |
| `BooleanQueryBuilder::new()` | ブール結合 | `.must(q1).should(q2).must_not(q3).build()` |
| `ConstantScoreQuery::new(query)` | `query` のマッチを、それぞれブースト（デフォルト 1.0）で採点。DSL の `clause^=score` | `ConstantScoreQuery::new(q).with_boost(2.0)` |
| `FuzzyQuery::new(field, term)` | あいまい一致（デフォルト max_edits=2、近い順に 50 個のタームをスコアの対象にする） | `FuzzyQuery::new("body", "programing").max_edits(1)` |
| `WildcardQuery::new(field, pattern)` | ワイルドカード | `WildcardQuery::new("file", "*.pdf")` |
| `NumericRangeQuery::new(...)` | 数値範囲 | [Lexical Search](../concepts/search.md) を参照 |
| `DateTimeRangeQuery::between(field, start, end)` | 日時範囲（`new(...)` は `Option<DateTime<Utc>>` の境界、`from_literals(...)?` は DSL リテラルを受け取る） | [Lexical Search](../concepts/search.md) を参照 |
| `GeoDistanceQuery::within_radius(...)` | 2D 地理半径 | [Lexical Search](../concepts/search.md) を参照 |
| `GeoBoundingBoxQuery::within_bounding_box(...)` | 2D 地理バウンディングボックス | [Lexical Search](../concepts/search.md) を参照 |
| `GeoPolygonQuery::within_polygon(...)` | 穴を持てる 2D 地理多角形 | [Lexical Search](../concepts/search.md) を参照 |
| `GeoPolylineQuery::within_distance(...)` | 2D 地理の折れ線から距離以内 | [Lexical Search](../concepts/search.md) を参照 |
| `Geo3dDistanceQuery::new(field, center, distance_m)` | 3D ECEF 球 | [3D 地理検索](../concepts/geo3d.md) を参照 |
| `Geo3dBoundingBoxQuery::new(field, min, max)?` | 3D ECEF 軸並行バウンディングボックス（どれかの軸で `min` が `max` より大きいと誤り） | [3D 地理検索](../concepts/geo3d.md) を参照 |
| `GeoNearestQuery::new(field, center, k)` | 2D 地理 k-NN | [GeoNearestQuery](../concepts/search/lexical_search.md#geonearestquery) を参照 |
| `Geo3dNearestQuery::new(field, center, k)` | 3D ECEF k-NN | [3D 地理検索](../concepts/geo3d.md) を参照 |
| `Geo3dPolylineQuery::new(...)` | 3D ECEF の折れ線から距離以内 | [3D 地理検索](../concepts/geo3d.md) を参照 |
| `Geo3dPolygonQuery::new(field, polygon)` | 3D ECEF の点で、地球の中心から見た方向が穴あきの多角形の内側にあるもの（`Geo3dPolygon::new(exterior, holes)?`） | [3D 地理検索](../concepts/geo3d.md) を参照 |
| `SpanNearQuery::new(...)` | 近接 | [Lexical Search](../concepts/search.md) を参照 |
| `PrefixQuery::new(field, prefix)` | 前方一致 | `PrefixQuery::new("body", "pro")` |
| `RegexpQuery::new(field, pattern)?` | 正規表現一致 | `RegexpQuery::new("body", "^pro.*ing$")?` |

## クエリパーサー

| パーサー | 説明 |
| :--- | :--- |
| `LexicalQueryParser::new(analyzer)` | Lexical DSL クエリをパース |
| `VectorQueryParser::new(embedder)` | Vector DSL クエリをパース |
| `UnifiedQueryParser::new(lexical, vector, vector_fields)` | Lexical / Vector 両方を含むハイブリッド DSL クエリをパース。`vector_fields` はスキーマのベクトルフィールド名の集合 |
| `engine.unified_query_parser()?` | Engine のスキーマに合わせた `UnifiedQueryParser`。ベクトルフィールド、マルチベクトルフィールド、すべてのフィールド名を設定し、未知のフィールドをエラーにする |

## Analyzer

| 型 | 説明 |
| :--- | :--- |
| `StandardAnalyzer` | RegexTokenizer + 小文字化 + ストップワード |
| `SimpleAnalyzer` | トークン化のみ（フィルタリングなし） |
| `EnglishAnalyzer` | RegexTokenizer + 小文字化 + 英語ストップワード |
| `JapaneseAnalyzer` | 日本語形態素解析 |
| `KeywordAnalyzer` | トークン化なし（完全一致） |
| `PipelineAnalyzer` | カスタムTokenizer + フィルタチェーン |
| `PerFieldAnalyzer` | フィールドごとのAnalyzerディスパッチ |

## Embedder

| 型 | Feature Flag | 説明 |
| :--- | :--- | :--- |
| `CandleBertEmbedder` | `embeddings-candle` | ローカルBERTモデル |
| `OpenAIEmbedder` | `embeddings-openai` | OpenAI API |
| `CandleClipEmbedder` | `embeddings-multimodal` | ローカルCLIPモデル |
| `CandleColbertEmbedder` | `embeddings-candle` | MultiVector フィールド用のトークンベクトルを出すローカル ColBERT モデル（`with_options(model, CandleColbertOptions)` で revision と長さを指定） |
| `PrecomputedEmbedder` | *(デフォルト)* | 事前計算済みベクトル |
| `PerFieldEmbedder` | *(デフォルト)* | フィールドごとのEmbedderディスパッチ |

トークン単位の Embedder は `TokenEmbedder`（`embed_tokens(inputs, EmbedRole)`、`token_dimension()`）も実装し、`Embedder::as_token_embedder()` でそれを返します。[トークン単位の Embedder](../concepts/embedding.md#トークン単位の-embedder) を参照してください。

## Storage

| 型 | 説明 |
| :--- | :--- |
| `MemoryStorage` | インメモリ（非永続） |
| `FileStorage` | ファイルシステムベース（メモリマップドI/O用の `use_mmap` をサポート） |
| `StorageFactory::create(config)` | 設定から作成 |

## DataValue

| バリアント | Rust型 |
| :--- | :--- |
| `DataValue::Null` | -- |
| `DataValue::Bool(bool)` | `bool` |
| `DataValue::Int64(i64)` | `i64` |
| `DataValue::Float64(f64)` | `f64` |
| `DataValue::Text(String)` | `String` |
| `DataValue::Bytes(Vec<u8>, Option<String>)` | `(data, mime_type)` |
| `DataValue::Vector(Vec<f32>)` | 事前計算済みベクトル |
| `DataValue::DateTime(DateTime<Utc>)` | `chrono::DateTime<Utc>` |
| `DataValue::Geo(GeoPoint)` | `(latitude, longitude)`（WGS84） |
| `DataValue::GeoEcef(GeoEcefPoint)` | `(x, y, z)` ECEF 直交座標系（メートル単位） |
| `DataValue::Int64Array(Vec<i64>)` | 多値整数（`multi_valued` フィールドオプションが必要） |
| `DataValue::Float64Array(Vec<f64>)` | 多値浮動小数点数（`multi_valued` フィールドオプションが必要） |
| `DataValue::GeoArray(Vec<GeoPoint>)` | 多値 2D 地理ポイント（`multi_valued` フィールドオプションが必要） |
| `DataValue::GeoEcefArray(Vec<GeoEcefPoint>)` | 多値 3D ECEF ポイント（`multi_valued` フィールドオプションが必要） |
| `DataValue::DateTimeArray(Vec<DateTime<Utc>>)` | 多値の時刻（`multi_valued` フィールドオプションが必要） |
| `DataValue::BoolArray(Vec<bool>)` | 多値の真偽値（`multi_valued` フィールドオプションが必要） |
| `DataValue::TextArray(Vec<String>)` | 多値の文字列（`multi_valued` フィールドオプションが必要） |
| `DataValue::BytesArray(Vec<(Vec<u8>, Option<String>)>)` | 多値のバイナリデータ。各要素が独自の任意 MIME タイプを持つ（`multi_valued` フィールドオプションが必要。インデックスされない） |
| `DataValue::VectorArray(Vec<Vec<f32>>)` | MultiVector フィールドのトークンベクトル（フィールドの次元を持つベクトル 1〜8,192 本。文書ストアには保存されない） |
