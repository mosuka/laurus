# Lexical 検索

Lexical 検索は、転置インデックスに対してキーワードをマッチングすることでドキュメントを検索します。Laurus は、完全一致、フレーズ一致、あいまい一致など、豊富なクエリタイプを提供します。

## 基本的な使い方

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::LexicalSearchQuery;

let request = SearchRequestBuilder::new()
    .lexical_query(
        LexicalSearchQuery::Obj(
            Box::new(TermQuery::new("body", "rust"))
        )
    )
    .limit(10)
    .build();

let results = engine.search(request).await?.results;
```

## クエリタイプ

### TermQuery

特定のフィールドに完全一致するタームを含むドキュメントをマッチングします。

```rust
use laurus::lexical::TermQuery;

// Find documents where "body" contains the term "rust"
let query = TermQuery::new("body", "rust");
```

> **注意:** タームは解析後にマッチングされます。フィールドが `StandardAnalyzer` を使用している場合、インデキシングされたテキストとクエリタームの両方が小文字化されるため、`TermQuery::new("body", "rust")` は元テキスト内の "Rust" にもマッチします。

### PhraseQuery

正確なタームの並びを含むドキュメントをマッチングします。

```rust
use laurus::lexical::query::phrase::PhraseQuery;

// Find documents containing the exact phrase "machine learning"
let query = PhraseQuery::new("body", vec!["machine".to_string(), "learning".to_string()]);

// Or use the convenience method from a phrase string:
let query = PhraseQuery::from_phrase("body", "machine learning");
```

フレーズクエリは、ターム位置情報が格納されている必要があります（`TextOption` のデフォルト設定）。多値テキストフィールド（`multi_valued = true`）では、各要素がフィールドの `position_increment_gap`（デフォルト 100）で区切られた 1 本の位置列を共有するため、slop がその gap に達しない限りフレーズが 2 つの要素をまたぐことはありません —— 詳細は [スキーマとフィールド](../schema_and_fields.md) を参照してください。

フレーズクエリは、まず各位置のターム（積み重なったシノニムなどの代わりのタームも含む）をすべて含むドキュメントの共通部分を求め（posting の最も少ない位置が先導します）、そのドキュメントでだけ位置を照らし合わせます（Issue #579）。Boolean クエリの中では、すべての句がそろうドキュメントの位置だけを読みます。例外は[二相の照合](#二相の照合)にあります。

### BooleanQuery

複数のクエリをブーリアン論理で結合します。

```rust
use laurus::lexical::query::boolean::{BooleanQuery, BooleanQueryBuilder, Occur};

let query = BooleanQueryBuilder::new()
    .must(Box::new(TermQuery::new("body", "rust")))       // AND
    .must(Box::new(TermQuery::new("body", "programming"))) // AND
    .must_not(Box::new(TermQuery::new("body", "python")))  // NOT
    .build();
```

| Occur | 意味 | DSL での表現 |
| :--- | :--- | :--- |
| `Must` | ドキュメントが必ずマッチしなければならない | `+term` または `AND` |
| `Should` | ドキュメントがマッチすべき（スコアをブースト） | `term` または `OR` |
| `MustNot` | ドキュメントがマッチしてはならない | `-term` または `NOT term` |
| `Filter` | 必ずマッチする必要があるが、スコアには影響しない | `+term^=0`（[ConstantScoreQuery](#constantscorequery) を参照） |

`minimum_should_match`（`BooleanQuery::with_minimum_should_match`、`BooleanQueryBuilder::minimum_should_match`）は、ドキュメントがマッチしなければならない `Should` 句の数です。Lucene の `minimumNumberShouldMatch` と同じです（Issue #2035）。`Should` 句の数を超える値では何もマッチせず、`Should` 句が無いときの 1 も同じです。`Should` 句の数と等しい値では、すべての `Should` 句が必須になります。既定の 0 では、`Must` 句か `Filter` 句があれば `Should` 句は任意になり、無ければ 1 と同じく `Should` 句のどれか 1 つが必要です。この値はどのドキュメントがマッチするかを決めるだけで、スコアは変えません。マッチのスコアは、値が 0 のときと同じです。クエリ DSL はこの値を設定しません。

`Must` 句も `Should` 句も無い `BooleanQuery`（filter だけ、除外だけ、またはその両方）は、boost にかかわらず、どのマッチにもスコア 0 を付けます。Lucene と Elasticsearch の filter、Elasticsearch の除外だけのクエリと同じです。別のクエリの中では何も足さず、`min_score` が 0 より大きいと何も返しません。Issue #1744 までは、1 つのドキュメントに 1 回だけ現れる語のスコアを付けていました（並列検索の filter だけのクエリは 0 でした）。

`Engine::search` は、filter と合わせて葉の節が 1024 個を超えるクエリや、Boolean のクエリが 30 段を超えて入れ子になったクエリを、検索の前に断ります。Lucene の `IndexSearcher.maxClauseCount` と Elasticsearch の `indices.query.bool.max_nested_depth` と同じです（Issue #1965）。どちらも engine の [`QueryLimits`](../../laurus/engine.md#クエリの上限) の既定値です。

#### 二相の照合

フレーズのように、一致を見つけるより確かめるほうが高くつく句は、Boolean クエリの中で二相に分けて照合します。Lucene の `TwoPhaseIterator` と同じ形です（Issue #579）。

- **近似**は安い部分です。フレーズなら、各位置のタームのどれかを含むドキュメントです。
- **確かめ**は高くつく部分です。そうしたドキュメントの中の、フレーズの位置です。

AND（`Must` 句と `Filter` 句、および `minimum_should_match` の下で数える `Should` 句）、除外（`MustNot` 句）、Boolean の scorer は、このような句を近似で動かします。そして、すべての句の近似がそろうドキュメントでだけ確かめます。AND は、二相の句を安い確かめから順に確かめます。そのため、フレーズ `AND` タームは、そのタームとフレーズのすべてのタームを含むドキュメントの位置だけを読み、ほかは読みません。ただし、次の例外があります。

- Boolean クエリの `parallel` の検索は、句を 1 つずつ単独で検索するので、そこのフレーズは候補を全部読みます。
- キャッシュできる `Filter` 句は、まだ[フィルタ結果キャッシュ](#フィルタ結果キャッシュfilter-result-cache)に無いときに、全部を読みます。
- `Should` 句を数える Boolean クエリ（`Must` 句か `Filter` 句があって `minimum_should_match` が 1 以上、または、どちらも無くて 2 以上）は、下の block-max MaxScore で走らないときは、採点のために句ごとに別の matcher を持ちます。そのため、一致したドキュメントの位置は、見つけるときと採点するときの 2 回読みます。それ以外の Boolean クエリは、入れ子のものも含めて、ドキュメントを見つけた matcher からそのまま採点し、1 回だけ読みます（Issue #2121）。Lucene の `ConjunctionScorer`・`DisjunctionSumScorer` と同じです。

- AND は、二相でない句があれば、それを先頭にして進みます。
- Boolean クエリの中に入れ子にした OR・AND・除外は、句のどれかが二相なら、それ自身も二相です。
- グラフのフレーズ（複数語の同義語を通る引用符の値）も二相です（Issue #1936）。近似は、グラフの隣り合う節の間の区切りごとに、その区切りをまたぐ辺（どのタームもインデックスにある道の上の辺）のタームのどれかを含むドキュメントです。そうしたドキュメントでは、どのタームを含むかだけを見て辺をたどり、どの道もタームがそろわないドキュメントを除きます。位置を読むのはその後で、タームごとに 1 回です。
- span クエリも二相です（Issue #1936）。span は、near クエリでは句ごとに、containing・within クエリでは両側に span が要ります。そのため近似は、span クエリのタームを全部含むドキュメントです。位置を読むのはそうしたドキュメントでだけで、タームごとに 1 回読んで span を作ります。laurus の外で実装した span クエリ（`span_plan` を返さない `SpanQuery`）と、それを含む span クエリは、今までどおり matcher を作るときに一致を全部求めます。
- geo クエリは、matcher を作るときに一致を全部求めるので、二相ではありません。ただし、`Must` 句か `Filter` 句のある Boolean クエリの、`Must` 句・`Should` 句・キャッシュから読まない `Filter` 句と、`MustNot` 句の `GeoDistanceQuery`・`GeoBoundingBoxQuery`・`GeoPolygonQuery`・`GeoPolylineQuery` と、その `Geo3d` 版（`Geo3dDistanceQuery`・`Geo3dBoundingBoxQuery`・`Geo3dPolygonQuery`・`Geo3dPolylineQuery`）と、それを `ConstantScoreQuery` で包んだものは別です（Issue #1951）。BKD tree をたどってマッチする点の数に比べて十分に少ないドキュメントのほかの句（`MustNot` 句では、除外される側の句）が先頭に立つと、その句のドキュメントを 1 件ずつ DocValues で確かめ、そのときは二相です。[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery) を参照してください。

`Should` 句だけを 2 つ以上持つ Boolean クエリで（`minimum_should_match` の値は問わない）、句がどれもターム・同義語・フレーズ・グラフのフレーズか、`RewriteMethod::ConstantScore` の `WildcardQuery`・`PrefixQuery`・`RegexpQuery`・`FuzzyQuery`（前の 3 つでは既定）なら、`parallel` でない上位 k 件の検索は Boolean の scorer の代わりに block-max MaxScore で走ります（Issue #2024、Issue #2042）。Lucene がこの形のクエリを `MaxScoreBulkScorer` で、`minimum_should_match` が 1 を超えるなら `WANDScorer` で走らせるのと同じです。ドキュメントを、句の block の境目で終わる窓に分けて進み、窓ごとに、その窓での点数の上限を句が持つドキュメントの数で割った値で句を並べます。上位 k が埋まると、この順で先頭から、上限を足しても k 番目の点数を越えない句が non-essential になります。そうした句だけが持つドキュメントは上位 k に届かないので飛ばし、non-essential な句は、ほかの句が持つドキュメントでだけ 1 句ずつ読み、残りの句の上限を足してもそのドキュメントが上位 k に入らなくなったら止めます。上位 k が埋まるまでと、総数を正確に数える間は、すべての句を読みます。各ドキュメントの点数は、Boolean の scorer と同じく、句の点数を句の順に足し、その和にクエリの boost を掛けて出します。そのため、ヒットとその点数は、すべての一致を採点する検索とビット単位で同じです。フレーズの句は、位置を確かめながら一致から一致へ動かします。フレーズの上限は BM25 の上限 `boost × (位置ごとの IDF の和) × (k1 + 1)` で、どの block でも同じです（Issue #1936）。グラフのフレーズの上限も同じ式で、IDF は道に沿った和の最大です。boost には、道に沿ったブーストの積の最大が掛かります。`RewriteMethod::ConstantScore` の句は、どの一致にも boost を点数として付けるので、その boost がどの窓でも上限です（Issue #2042）。その句のドキュメント（一致するすべてのタームのドキュメント）は、検索がたどる前に集めます。全部の句の上限を点数と同じ順に足しても k 番目の点数を越えなくなったら、検索は終わります。そのため、どの句も定数を点数に付ける検索は、全部の句に一致するドキュメントで上位 k が埋まると終わります（Issue #2131）。

`minimum_should_match` の m が 1 を超えるとき（Issue #2036）、ドキュメントは `Should` 句のうち m 句に一致しなければなりません。そのため、上限によらず、どの m − 1 句も non-essential にできます。それらの句だけが持つドキュメントは、一致する句が足りないからです。Lucene の `WANDScorer` が句を tail に置くのと同じです。上位 k が埋まるまでと、総数を正確に数える間は、持つドキュメントの多い m − 1 句を non-essential にし、残りの句のドキュメントだけを候補にします。候補ごとに一致した句を数え、まだ読んでいない non-essential な句を足しても m に届かなくなったら落とし、m 句に一致したものだけを集めます。句は点数によらず数え、点数が 0 でも 1 句と数えます。1 つでもドキュメントに一致する句が m 句に満たない segment では、どのドキュメントも一致しません。ヒットとその点数は、これも Boolean の scorer とビット単位で同じです。`minimum_should_match` が 0 か 1 のクエリは、それが無いクエリと同じに走ります。

`Must` 句を 1 つと `Should` 句を 1 つ以上持ち、`minimum_should_match` の無い Boolean クエリで、句がどれも上に挙げた種類なら、`parallel` でない上位 k 件の検索は、これも block-max MaxScore で走ります（Issue #2034）。Lucene がこの形のクエリを `ReqOptSumScorer` で走らせるのと同じです。`Must` 句が先頭に立ち、上位 k が埋まる前も後も、その句のドキュメントだけが候補になります。`Should` 句は、上位 k が埋まると上と同じく non-essential になり、それが無いと候補が上位 k に届かない間は、上限の大きい `Should` 句を必須にします。窓は `Must` 句が今いるドキュメントより前からは始めず、窓の中の全部の句の上限を足してもドキュメントが上位 k に入らなければ、その窓を飛ばします。ヒットとその点数は、これも Boolean の scorer とビット単位で同じです。

これらのクエリは、`MustNot` 句があっても block-max MaxScore で走ります。`MustNot` 句の種類は問いません。`rust -java` のように、ターム 1 つに `MustNot` 句が付いたクエリも同じです（Issue #2127）。`MustNot` 句は窓の計算に加わりません。`MustNot` 句が無ければ集めるドキュメントでだけ、最後に確かめます。そのため、飛ばしたドキュメントと、点数が上位 k に届かないドキュメントは確かめません。`MustNot` 句のどれかに一致したドキュメントは集めないので、k 番目の点数を上げません。インデックスの大半に一致する句のように、確かめたドキュメントの半分より多くが除外されていたら、その後は non-essential な句を読む前に確かめ、残ったドキュメントでだけ non-essential な句を読みます。Lucene の `ReqExclBulkScorer` は、代わりに、除外するドキュメントを窓ごとに bit set に読み込みます。ヒットとその点数、正確な総数は、これも Boolean の scorer と同じです。

`+(rust go) #filter` のように、OR の横に `Filter` 句が 1 つあるクエリも、フィルタのドキュメントが[フィルタ結果キャッシュ](#フィルタ結果キャッシュfilter-result-cache)に入った後は block-max MaxScore で走ります（Issue #2131）。`Engine::search` は、フィルタのクエリが付いた OR をこの形にします。OR は、上に挙げた種類の `Should` 句だけを 2 つ以上持ち、ドキュメントがそのうち 1 句に一致すればよいものです。OR にも、それを包む Boolean クエリにも、`MustNot` 句があってかまいません。`+(rust go) -java` のようにフィルタの無い入れ子は、`minimum_should_match` の値を問わず、`rust go -java` と同じに走ります。入れ子にせずに 1 つの Boolean クエリで書くなら、フィルタの横の `Should` 句には `minimum_should_match` の 1 が要ります。それが無いと、`Should` 句はどれにも一致しなくてよいからです。

segment ごとに、フィルタがその segment に残すドキュメントの数で、次の 2 つから進み方を選びます。

- **窓で進む**: フィルタが多く残すとき。上と同じ進み方で、窓はフィルタの次のドキュメントより前からは始めません。集めるはずのドキュメントは、`MustNot` 句と同じく最後にフィルタに確かめます。確かめたドキュメントの半分より多くが落ちたら、その後は先に確かめます。
- **フィルタのドキュメントをたどる**: フィルタが少ししか残さないとき。フィルタのドキュメントを順に進み、そこで句を採点します。残りのドキュメントでの句の上限を足しても上位 k に入らなくなったら終わります。

少ししか残さないとは、segment のドキュメント `n` 件のうち、`n / 2` 以下で、かつ `8 × √(n × max(k, t / 8))` 以下を残すことです。`k` は求めるヒットの数、`t` は `track_total_hits` で数える一致の数です。1,000,000 件の segment の上位 10 件で、一致を数えないなら、25,298 件です。窓で進むと、残ったドキュメントから上位 k 件を見つけるまでに約 `n × k / 残る件数` 件を読みます。そのため、残る件数の 2 乗が `n × k` に比例するところで、2 つの進み方が釣り合います。総数を正確に数える間は窓を飛ばせないので、半分の条件だけで選びます。

フレーズかグラフのフレーズを含む OR は、フィルタがインデックス全体でもその segment でもドキュメントの半分より多くを残すときは窓で進み、それ以外では Boolean 自身の matcher で走ります。この matcher は、フィルタが残すドキュメントでだけフレーズの位置を確かめます。窓で進むと、ほかのドキュメントでも確かめることになります。

フィルタを初めて使う検索は Boolean 自身の matcher で走り、そこでフィルタのドキュメントがキャッシュに入ります。キャッシュに入らないフィルタの検索は、いつもそう走ります。

次のクエリは、Boolean 自身の matcher と scorer で走ります。

- `Must` 句を 2 つ以上持つクエリ（`Should` 句の有無を問わない）
- `Must` 句と `Should` 句を持ち、`minimum_should_match` のあるクエリ
- フィルタ結果キャッシュに無い `Filter` 句のあるクエリと、`Filter` 句を 2 つ以上持つクエリ
- `Filter` 句の横に、`Must` 句、1 を超える `minimum_should_match`、または一致しなくてよい `Should` 句があるクエリ
- `Filter` 句の横にフレーズかグラフのフレーズがあり、フィルタの残すドキュメントがインデックス全体かその segment で半分以下のクエリ
- ただ 1 つの `Must` 句が Boolean クエリで、内側と外側の両方に boost があるクエリ
- フレーズや前方一致のようにターム以外の句が 1 つだけで、`MustNot` 句のあるクエリ

matcher は、句がそろうドキュメントを見つけてから、そこで句を採点します。上位 k が埋まると、句の上限を足しても k 番目の点数を越えない block は飛ばします。

### ConstantScoreQuery

包むクエリと同じ文書にマッチし、関連度によらず、各マッチをブースト（デフォルト `1.0`）で採点します。Lucene の `ConstantScoreQuery`、Elasticsearch の `constant_score` と同じです（Issue #580）。DSL では、句の後の `^=` が句を包みます。`title:rust^=2` のように書きます（[定数スコア](../query_dsl.md#定数スコア)を参照）。

```rust
use laurus::lexical::query::ConstantScoreQuery;

// body に "rust" を含む文書は、何回含んでもスコア 2
let query = ConstantScoreQuery::new(Box::new(TermQuery::new("body", "rust"))).with_boost(2.0);
```

- **`Filter` の句との違い:** どちらも、持つクエリを採点せずにマッチしますが、`ConstantScoreQuery` はブーストのスコアを付け、`Filter` の句は 0 を足します。ブースト 0 の `ConstantScoreQuery` の `Must` の句は、包むクエリの `Filter` の句として検索されます。どちらも必須で、スコアに何も足さないためです。DSL では `+clause^=0` です。
- **包むクエリは rewrite しません。** `Filter` の句と同じです。中の `FuzzyQuery` は、採点する fuzzy のように近いタームだけに絞らず、距離内のすべてのタームにマッチします（[FuzzyQuery](#fuzzyquery) を参照）。
- **ブースト:** 包むクエリに付けたブーストはスコアに効きません。フィールドのブーストは包むクエリに渡るので、定数は変わりません。どちらのブーストも有限で `0` 以上でなければなりません。
- **ハイライト**は、包むクエリのタームを強調します。
- **フィルターのキャッシュ:** `Filter` の句の中では、`ConstantScoreQuery` は包むクエリのキーで[フィルターのキャッシュ](#フィルタ結果キャッシュfilter-result-cache)から読まれます。それ以外の所では、キャッシュを通さず、包むクエリでマッチします。上位のヒットを求める検索は途中で止まれますが、キャッシュを通すと、先にインデックス全体のマッチをすべて集めることになるためです。

### FuzzyQuery

指定された編集距離（レーベンシュタイン距離）内のタームをマッチングします。

```rust
use laurus::lexical::query::fuzzy::FuzzyQuery;

// Find documents matching "programing" within edit distance 2
// This will match "programming", "programing", etc.
let query = FuzzyQuery::new("body", "programing");  // default max_edits = 2
```

スコアの対象になるのは近い順のタームで、Lucene と同じくデフォルトで 50 個です。近さは `1 - 距離 / 短いほうのタームの長さ`（文字数で数え、`0` 以上）で、完全に一致するタームは `1` になり、外れることはありません。同じ近さなら文書頻度の高い順です。この値は、タームのスコアの係数にもなります。どのタームも、その中で最も頻出するタームの文書頻度でスコアを付けるので、どれだけ希少かはスコアに関わりません。

距離の内にあるタームは、Lucene の `FuzzyTermsEnum` と同じく、問い合わせのタームから作る Levenshtein オートマトンで見つけます。オートマトンは初めて使うときに作り、問い合わせが持ち続けます。2 編集までは、固定した先頭を持つフィールドのタームを、その文字を 1 回読むだけで調べ、タームごとに動的計画法を回しません。あるタームの接頭辞で始まるタームをオートマトンがすべて拒むと分かったら、その接頭辞で始まる後続のタームは、組み直しも判定もせずに越えます。Lucene の `IntersectTermsEnum` が、ターム辞書の部分木を丸ごと離れるのと同じ考えです。辞書の block の中では、そうしたタームは前置き圧縮の長さだけで分かり、丸ごと書かれた block の最初のタームは、その先頭のバイトで分かります。3 編集以上は、Lucene と同じく `InvalidArgument` で断ります（Issue #1965）。固定した先頭の後が 128 文字を超える問い合わせのターム（オートマトンを作るほうが、タームを調べるより時間がかかる）は、動的計画法で各タームを調べます。どちらでも、見つかるタームとその距離は同じです。

`max_expansions` はタームの数（1 以上）を、`with_rewrite_method` はスコアの付け方を決めます。2 つは 1 つの設定で、後の呼び出しが有効です。

| `RewriteMethod` | スコア | そのクエリの検索で返るヒット |
| :--- | :--- | :--- |
| `TopTermsBlended { max_expansions }`（デフォルト、50） | 近い順のタームの BM25 に係数を掛けたもの。どのタームも、その中で最も頻出するタームと同じ文書頻度とみなす | そのどれかのタームを含むドキュメント |
| `TopTermsScoring { max_expansions }` | 近い順のタームの BM25 に係数を掛けたもの | そのどれかのタームを含むドキュメント |
| `ConstantScore` | ブーストの値 | すべてのマッチ |
| `BooleanQuery` | マッチしたすべてのタームの BM25 に係数を掛けたもの | すべてのマッチ。コストは[後述](#ワイルドカードプレフィックス正規表現クエリのマッチとスコア) |

フィルターと `MustNot` 句はスコアを使わずマッチだけを使うので、どの方法でも、マッチするすべてのタームが対象になります。

Issue #1740 までは、`max_expansions` や `with_rewrite_method` の指定にかかわらず、マッチするすべてのタームを、係数なしでスコアの対象にしていました。

### WildcardQuery

ワイルドカードパターンを使用してタームをマッチングします。

```rust
use laurus::lexical::query::wildcard::WildcardQuery;

// '?' matches exactly one character, '*' matches zero or more
let query = WildcardQuery::new("filename", "*.pdf")?;
let query = WildcardQuery::new("body", "pro*")?;
let query = WildcardQuery::new("body", "col?r")?;  // matches "color", not "colour"
let query = WildcardQuery::new("body", r"why\?")?;  // matches "why?"
```

パターンは Lucene の `WildcardQuery` と同じに読みます。`*` と `?` は、改行を含むどの文字にもマッチします。バックスラッシュは、次の 1 文字をどの文字でもそのままの文字にします（`\*`、`\?`、`\\` は `*`、`?`、`\` に、`\d` は `d` にマッチします）。パターンの末尾のバックスラッシュは、バックスラッシュそのものです。ほかの文字は、`.` や `+` も含めてその文字にマッチするので、正規表現の大きさの上限を超えるほど長いパターン（たとえば `?` が 10 万個）を除き、エラーになるパターンはありません。Issue #1745 までは、バックスラッシュが次の文字と一緒に正規表現に渡り、`te\dt` が `te1t` にマッチし、`a\pb` はエラーになっていました。

### PrefixQuery

特定のプレフィックスで始まるタームを含むドキュメントをマッチングします。

```rust
use laurus::lexical::query::prefix::PrefixQuery;

// Find documents where "body" contains terms starting with "pro"
// This matches "programming", "program", "production", etc.
let query = PrefixQuery::new("body", "pro");
```

### RegexpQuery

正規表現パターンにマッチするタームを含むドキュメントをマッチングします。

```rust
use laurus::lexical::query::regexp::RegexpQuery;

// Find documents where "body" contains terms matching the regex
let query = RegexpQuery::new("body", "^pro.*ing$")?;

// Match version-like patterns
let query = RegexpQuery::new("version", r"^v\d+\.\d+")?;
```

> **注意:** `RegexpQuery::new()` は `Result` を返します。正規表現パターンは構築時にバリデーションされ、無効なパターンの場合はエラーが返されます。

#### ワイルドカード・プレフィックス・正規表現クエリのマッチとスコア

`WildcardQuery`・`PrefixQuery`・`RegexpQuery` は、マッチするタームがいくつあっても、そのどれかを含むすべてのドキュメントにマッチします。Issue #1740 までは、文書頻度の低い 50 個のタームのドキュメントだけが見つかり、`MustNot` 句としてもそれだけを除外していました。

スコアは Lucene と同じく**定数スコア（constant scoring）**で、どのマッチもクエリのブースト（デフォルト `1.0`）になります。タームの頻度は、パターンにどれだけ合うかをほとんど表さないためです。`with_rewrite_method` で別のスコアの付け方を選べます。

| `RewriteMethod` | スコア | そのクエリの検索で返るヒット |
| :--- | :--- | :--- |
| `ConstantScore`（デフォルト） | ブーストの値 | すべてのマッチ |
| `TopTermsScoring { max_expansions }` | マッチしたタームのうち文書頻度の高い `max_expansions` 個の BM25 | そのどれかのタームを含むドキュメント |
| `TopTermsBlended { max_expansions }` | 同じ。ただし、どのタームも、その中で最も頻出するタームと同じ文書頻度とみなす | そのどれかのタームを含むドキュメント |
| `BooleanQuery` | マッチしたすべてのタームの BM25 | すべてのマッチ。コストはタームの数より速く増え、大きなセグメントでは 1 万個で数分かかります |

フィルターと `MustNot` 句はスコアを使わずマッチだけを使うので、どの方法でも、マッチするすべてのタームが対象になります。

検索のコストは、マッチするタームの数と、それを含むドキュメントの数に応じて増えます。`?` か `*` で始まるワイルドカードと、先頭の `^` の後に文字どおりの部分がない正規表現は、そのフィールドのすべてのタームと比べられます。

既定の `ConstantScore` では、検索がヒットを集める前に、マッチするすべてのタームのドキュメントを集めます。それがセグメントのドキュメント ID の 1/128 に達すると、Lucene の `DocIdSetBuilder` と同じく、セグメントはそれを ID の範囲に 1 ID 1 ビットの bitset で持ち、検索はそのビットを順にたどります。並べ替えも写しもしません（Issue #2041）。厳密な合計を数えない上位 k 件の検索は、Lucene の blended rewrite と同じく、セグメントで 512 を超えるドキュメントを持つタームのうち、ドキュメントの多い最大 16 個のポスティングリストを読まずに持ち、ほかのタームのドキュメントと並べてたどります。これらのリストは、k 番目のスコアがクエリの定数のスコアに達するまでしか読みません。クエリと稀なタームの OR のように、k 番目のスコアがそれに達しない検索は、リストを遠くまでたどることになります。そこで、リストの移動にかかった費用が、それらを集める費用に見合う量に達したら、残りを集めます。これで、こうした検索の費用を、検索の前にリストを集める費用の数倍の内に抑えます。厳密な合計を数える検索は、1 つの集合をたどるほうが安いので、すべてのタームのドキュメントを集めます（Issue #2045）。

### NumericRangeQuery

数値フィールドの値が指定された範囲内にあるドキュメントをマッチングします。

```rust
use laurus::lexical::NumericRangeQuery;
use laurus::lexical::core::field::NumericType;

// Find documents where "price" is between 10.0 and 100.0 (inclusive)
let query = NumericRangeQuery::new(
    "price",
    NumericType::Float,
    Some(10.0),   // min
    Some(100.0),  // max
    true,         // include min
    true,         // include max
);

// Open-ended range: price >= 50
let query = NumericRangeQuery::new(
    "price",
    NumericType::Float,
    Some(50.0),
    None,     // no upper bound
    true,
    false,
);
```

数値範囲クエリは**定数スコア（constant scoring）**です。マッチしたすべての
ドキュメントは同じスコア（クエリの boost、デフォルト `1.0`。有限で
`0` 以上）を受け取ります。これは Lucene の `PointRangeQuery` の
セマンティクスに従うものです。マッチングには
セグメントに BKD tree があればそれを使用し、対象フィールドの BKD tree を持たない
セグメント（例: そのフィールドを持つドキュメントが 1 件もないセグメントや、
`indexed = false, stored = true` と設定されたフィールド）では、そのセグメントに
実際に存在する保存済みドキュメントのみを走査するフォールバックを使用します。
走査も BKD tree と同じく値を数として比べるので、負の値と負の境界も一致し、
`-0.0` は `0.0` と等しく、`NaN` の値はどの範囲にも一致しません。

境界も `f64` として比べます。下限の `f64::NEG_INFINITY` と上限の
`f64::INFINITY` は、`None` と同じ文書に一致します。`NaN` の境界はどの値にも
一致しないので、クエリ、フィルタ、ほかのクエリの節のどれとして渡しても、
検索が `InvalidArgument` で失敗します。`NumericType::Integer` では、境界は
`i64` に切り捨てられ、無限大は `i64::MIN` か `i64::MAX` になります。

### DateTimeRangeQuery

`DateTime` フィールドの値が指定された範囲内にあるドキュメントをマッチングします。

```rust
use chrono::{TimeZone, Utc};
use laurus::lexical::DateTimeRangeQuery;

// Find documents where "created_at" is within 2024 (both bounds inclusive)
let query = DateTimeRangeQuery::between(
    "created_at",
    Utc.with_ymd_and_hms(2024, 1, 1, 0, 0, 0).unwrap(),
    Utc.with_ymd_and_hms(2024, 12, 31, 23, 59, 59).unwrap(),
);

// Open-ended range: created_at > 2024-06-15T12:00:00Z (exclusive)
let query = DateTimeRangeQuery::after(
    "created_at",
    Utc.with_ymd_and_hms(2024, 6, 15, 12, 0, 0).unwrap(),
);

// From textual bounds, using the same literal grammar as the query DSL
let query = DateTimeRangeQuery::from_literals(
    "created_at",
    Some("2024-01-01"),            // min (date only = midnight UTC)
    Some("2024-12-31T23:59:59Z"),  // max
    true,                          // include min
    true,                          // include max
)?;
```

`new(field, lower, upper, lower_inclusive, upper_inclusive)` は境界を
`Option<DateTime<Utc>>` で受け取ります。片側だけのヘルパーとして
`on_or_after`・`before`・`on_or_before` もあり、`.with_boost()` で定数スコア
（有限で `0` 以上）を設定します。クエリはフィールドの 1 次元 BKD ポイント
（マイクロ秒の小数部を持つ秒。秒未満の境界も正確に比較されます）に対して
評価され、定数スコアと保存済み
ドキュメントへのフォールバックは `NumericRangeQuery` と同じです。`from_literals` は
RFC 3339、オフセットなしの `YYYY-MM-DDTHH:MM:SS[.fff]`（UTC）、`YYYY-MM-DD`
（その日の 0 時 UTC）を受け付け、DSL の `created_at:[2024-01-01 TO 2024-12-31]` が
構築するクエリと同一です（[Query DSL](../query_dsl.md#範囲クエリ) 参照）。
`DateTime` フィールドに対してエポック秒を境界とする `NumericRangeQuery` も
従来どおり動作します。

### GeoDistanceQuery / GeoBoundingBoxQuery

2D 地理座標（WGS84 緯度・経度）に基づいてドキュメントをマッチングします。

```rust
use laurus::lexical::query::geo::{GeoBoundingBoxQuery, GeoDistanceQuery};

// Find documents within 10 km (= 10 000 m) of Tokyo Station (35.6812, 139.7671)
let query = GeoDistanceQuery::within_radius("location", 35.6812, 139.7671, 10_000.0)?; // distance in metres

// Find documents within a bounding box (min_lat, min_lon, max_lat, max_lon)
let query = GeoBoundingBoxQuery::within_bounding_box(
    "location",
    35.0, 139.0,  // min (lat, lon)
    36.0, 140.0,  // max (lat, lon)
)?;
```

どちらのクエリも距離ベースでスコアリングします（近いドキュメントほど高スコア。
円の中心、またはボックスの中心からの線形減衰）。マッチングにはセグメントに
BKD tree があればそれを使用し、座標は tree 自体から直接読み取ります —
そのためインデックスのみのフィールド（`indexed = true, stored = false`）でも
保存済みドキュメントなしで動作します。対象フィールドの BKD tree を持たない
セグメント（例: そのフィールドを持つドキュメントが 1 件もないセグメントや、
`indexed = false, stored = true` と設定されたフィールド）では、そのセグメントに
実際に存在する保存済みドキュメントのみを走査するフォールバックを使用します。

`Must` 句か `Filter` 句のある Boolean クエリでは、`GeoDistanceQuery`・
`GeoBoundingBoxQuery`・`GeoPolygonQuery`・`GeoPolylineQuery` と、その
`Geo3d` 版の句は、
ほかの必須の句のうち最も安い句（先頭）のドキュメントの数と、BKD tree を
たどってマッチする点の数の見積もりを比べます（Issue #1951）。見積もりは、
tree をたどるときにまとめて取るセルの点をすべてと、通る葉の点の半分を数えた
もので、tree の葉を読まずに内部の節から求めます。DocValues で確かめる geo の
句はほかの句の先頭にならないので、geo の句どうしは見積もりの小さい順に
決めます。先頭の句のドキュメントの数が、見積もりに
形ごとの係数を掛けた数より少なければ、geo の句は tree をたどらず、先頭の句の
ドキュメントだけを、それぞれの点をフィールドの DocValues から読み、tree を
たどるときと同じ判定で確かめます。Lucene の `IndexOrDocValuesQuery` と同じ
考え方です。係数は、どの点も距離で採点する円・`Geo` の箱・球・`Geo3d` の
折れ線が 1、内側のセルを点を判定せずにまとめて取る多角形と `Geo3d` の箱が
1/4、セルをまとめて取らず、通る葉の点をすべて、ほかより高い費用で判定する
`Geo` の折れ線が 2 です。
そうでないとき、またほかに先頭となる必須の句が無いときは、tree を
たどります。
どちらでも、同じドキュメントに同じスコアでマッチします。確かめには
フィールドの DocValues が要ります。`Geo` と `Geo3d` のフィールドは、
保存し（stored）、`doc_values` があるとき（どちらも既定）に DocValues を
書きます。また、どの
セグメントでも列が tree と同じ点を持つ必要があります。フィールドの `stored` を
変えた後にマージしたときのように、列に欠けた点があるセグメントでは、tree を
たどります。確かめを使う最初のクエリは、matcher を作るときに、そのフィールドの
tree を持つすべてのセグメントの列を丸ごと読み、セグメントはそれを、点の座標と
doc id の索引だけの詰めた列として持ち続けます。並べ替えが読む `doc_id -> value` の
表は作りません（Issue #1954）。2 次元の点は 1 点あたり 16 バイト、3 次元の点は
24 バイトで、そのほかに索引が、そのフィールドを持つ最初の文書から最後の文書までの id
1 つあたり 4 バイト、それらの文書が id の 8 分の 1 に満たないときは、文書 1 つあたり
20〜40 バイトの hash の索引になります（id が連続する 2 次元の 100 万点の 1 セグメントで
19 MiB。表なら 114 MiB）。`MustNot` の geo の句は、除外される側のドキュメントについてだけ
問われるので、その側が先頭になります。必須の句があれば、そのうち最も
ドキュメントの少ない句（`minimum_should_match` の下の `Should` 句の方が
少なければ、その句）、必須の句が無ければ `Should` 句、どちらも無ければ
生きているすべてのドキュメントです。`ConstantScoreQuery` で
包んだ geo のクエリは、包まれたクエリと同じく確かめ、どちらの道でもマッチは
`ConstantScoreQuery` の boost で採点されます。キャッシュできる `Filter` 句
（[フィルタ結果キャッシュ](#フィルタ結果キャッシュfilter-result-cache)から読み、
初めて使うときは tree をたどって埋めます）と、`parallel` の検索の句は、tree を
たどります。

`GeoDistanceQuery` は球面上で正確に動作します。haversine による判定の前に、
円を球冠（spherical cap）の緯度・経度範囲で囲い込むため、日付変更線
（経度 ±180°）をまたぐ円、極を含む円、高緯度の大きな円でも、半径内の
ドキュメントをすべてマッチします。`GeoBoundingBoxQuery` は、端を含む緯度・経度の
矩形です。`min_lon > max_lon` のときは、ボックスが日付変更線（経度 ±180°）を
またぎます（GeoJSON、RFC 7946 と同じ規約）。`within_bounding_box("location", -20.0,
175.0, -15.0, -175.0)` は、東経 175° から西経 175° までを覆います。端がちょうど
±180° のときは、もう一方の符号で保存された点（同じ経線）にもマッチし、幅や高さが
0 のボックスは、その線や点の上の点にマッチします。`min_lat > max_lat` はエラーです。

### GeoPolygonQuery

`Geo` フィールドの点が多角形（穴を持てる）の中にあるドキュメントにマッチします
（Issue #1596）。

```rust
use laurus::lexical::query::geo::{GeoPolygon, GeoPolygonQuery};

// 正方形の穴のある正方形: 最初が外周の環、続くのが穴で、
// それぞれ (lat, lon) の並び（閉じていてもいなくてもよい）
let query = GeoPolygonQuery::within_polygon(
    "location",
    &[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)],
    &[&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)]],
)?;

// GeoPoint の GeoPolygon からも作れる
let polygon = GeoPolygon::new(exterior, holes)?;
let query = GeoPolygonQuery::new("location", polygon).with_boost(2.0);
```

Lucene の多角形のクエリと同じく、どの一致も boost の値（指定しなければ `1.0`）
の点数になり、複数の値を持つフィールドは、どれか 1 点が中にあればマッチします。
辺は緯度・経度の上の直線です。Lucene と同じく、外周の辺と頂点の上の点は
マッチし、穴の辺と頂点の上の点はマッチしません。

辺は 2 つの頂点の間の近いほう、つまり経度の差が 180 度以下になる向きを通ります。
170 度から -170 度への辺は幅 20 度で日付変更線をまたぐので、太平洋の上の多角形を
分ける必要はなく、±180° の上の点はどちらの符号で保存されていてもマッチします。
180 度より広い辺には、間に頂点を置く必要があります。`GeoPolygon::new` は、
異なる点が 3 つ未満の環、範囲外の座標、どちらの向きにも通れる経度ちょうど
180 度の辺、極を囲む環を拒否します。自己交差は、Lucene と同じく調べません。

BKD ツリーを使うときは、多角形の中のセルを点ごとに判定せずにまとめて取り、
辺が通るセルの点だけを 1 つずつ判定します。そのフィールドの BKD ツリーを
持たないセグメントは、ほかの地理クエリと同じく保存済みドキュメントを走査します。
Boolean クエリの中では、より絞り込む句のドキュメントを DocValues で確かめる
こともあります。[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery)
を参照してください。

### GeoPolylineQuery

`Geo` フィールドの点が、頂点を順につないだ折れ線から指定の距離以内にある
ドキュメントにマッチします。道路、線路、川、経路の近くを探すときに使います
（Issue #1596）。

```rust
use laurus::lexical::query::geo::{GeoPolyline, GeoPolylineQuery};

// 東京から名古屋を経て大阪へ向かう経路から 2 km 以内。頂点は (lat, lon)
let query = GeoPolylineQuery::within_distance(
    "location",
    &[(35.68, 139.76), (35.17, 136.91), (34.69, 135.50)],
    2_000.0,
)?;

// GeoPoint の GeoPolyline からも作れる
let polyline = GeoPolyline::new(vertices)?;
let query = GeoPolylineQuery::new("location", polyline, 2_000.0).with_boost(2.0);
```

距離は `GeoDistanceQuery` と同じく地表の距離です。各辺は 2 つの頂点の間の
短いほうの大円の弧で、点から弧の最も近い点まで（垂線の足が弧の外なら近い端
まで）を測るので、端と角は丸くなります。多角形の辺は緯度・経度の上の直線
ですが、折れ線の辺は大円に沿うので、`(10, 0)` から `(10, 170)` への弧は
中ほどで北緯約 63.7 度まで上がります。点数は `GeoDistanceQuery` と同じく、
ドキュメントの最も近い点による `1 - d / distance_m` で、頂点が 1 つなら
`GeoDistanceQuery` と同じドキュメントと点数になります。`GeoPolyline::new`
は 1 つ以上の頂点を受け（同じ頂点が続いてもよく、長さ 0 の辺はその点）、
範囲外の座標と、対蹠点（とそこから約 640 m 以内）を結ぶ辺を拒否します。
対蹠点を結ぶ最短の弧は 1 つに決まらないためです。日付変更線をまたぐ辺に
特別な書き方は要りません。

BKD ツリーを使うときは、どの辺の範囲とも離れたセルを刈ります。辺の範囲は、
頂点の間にある弧の最も高い緯度を含めた緯度と、短いほうの経度を、距離だけ
広げたものです。残ったセルの点は、点数に距離が要るので 1 つずつ測ります。
辺は球面の円と大円の帯の木に入れてあるので、セルと点は、長くほぼ平行な
辺の組でも近くの辺だけを調べ、結果は全部の辺を調べるときと同じです
（Issue #1783、#1793）。そのフィールドの BKD
ツリーを持たないセグメントは、保存済みドキュメントを走査します。Boolean
クエリの中では、より絞り込む句のドキュメントを DocValues で確かめることも
あります。[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery)
を参照してください。

### GeoNearestQuery

`Geo` フィールドの点が、指定した地点に近い順に `k` 件のドキュメントにマッチします
（Issue #2142）。「ここから近いカフェ 10 件」を、半径を見積もらずに探せます。

```rust
use laurus::lexical::TermQuery;
use laurus::lexical::query::boolean::BooleanQueryBuilder;
use laurus::lexical::query::geo::{GeoNearestQuery, GeoPoint};

let tokyo_station = GeoPoint::try_new(35.6812, 139.7671)?;

// 東京駅に近い 10 件。5 km より遠いものは含まない
let nearest = GeoNearestQuery::new("location", tokyo_station, 10)
    .with_max_radius(5_000.0);

// 近いカフェ 10 件。5 km より遠いものは含まない
let query = BooleanQueryBuilder::new()
    .filter(Box::new(TermQuery::new("category", "cafe")))
    .must(Box::new(nearest))
    .build();
```

ほかの句と並べると、それらの句に合うドキュメントの中から `k` 件を選びます。上の
クエリは、5 km 以内にカフェが 10 件あれば、もっと近いほかの店がいくつあっても
10 件のカフェを返します。近い 10 件のうちのカフェだけを返すのではありません。

| 近い順のクエリと並べるもの | 選ぶ範囲 |
| :--- | :--- |
| `Must` 句・`Filter` 句 | その句にマッチするドキュメント |
| `MustNot` 句 | その句にマッチしないドキュメント |
| `Should` 句 | すべてのドキュメント。任意の句は、マッチしたドキュメントに点数を足すだけです |
| マッチにいくつか必要な `Should` 句（`minimum_should_match` の数。`Must` 句も `Filter` 句も無い Boolean クエリでは 1 つ） | 近い順のクエリがその `Should` 句の 1 つでなければ、必要な数の句にマッチするドキュメント。その 1 つなら、必要な数を 1 つ減らします |
| 別の近い順のクエリ | すべてのドキュメント。それぞれが自分の `k` 件を選ぶので、2 つを `Must` 句に置くと、両方が選んだドキュメントにマッチします |
| 要求の [`filter_query`](../../laurus/engine.md) | `filter_query` にマッチするドキュメント |

近い順のクエリを囲むすべての Boolean クエリの句が効き、近い順のクエリがどの句に
あっても同じです。`Must` 句と並べて `MustNot` 句に置くと、`Must` 句にマッチする
ドキュメントのうち近い `k` 件を除きます。`filter_query` の中の近い順のクエリは、
すべてのドキュメントから選びます。`filter_query` が通すドキュメントは、クエリに
よって変わりません。

距離は、`GeoDistanceQuery` と同じく地表の距離です。複数の点を持つドキュメントは、
最も近い点で測ります。距離が同じドキュメントは、先にインデックスしたほうを近いと
みなします。`d` メートル離れたドキュメントの点数は `1 / (1 + d / 1000)` にクエリの
boost を掛けた値で、その地点で 1、1 km で 0.5、9 km で 0.1 です。点数は、`k` や
ほかのドキュメントによって変わりません。点数は 32 ビットの数なので、2 つの
ドキュメントの距離がほとんど同じ（差が、5 km 先で約 1 mm、10,000 km 先で約 1 m
以内）だと、点数が同じになり、ID の順に並ぶことがあります。どの `k` 件を選ぶかは
距離で決めるので、影響を受けません。

検索は、フィールドの BKD tree を、地点に近いセルから順に読み、残りのセルにより近い
ドキュメントがありえなくなると止まります。そのため、時間は `k` とともに増え、地点の
周りのドキュメントの数では増えません。ほかの句と並べると、近いドキュメントから順に
何件かずつ、回ごとに 8 倍の件数を見て、句に合うものが `k` 件になるまで続けます。
句にマッチするドキュメントの数が次の回の件数に比べて少ないと分かり、フィールドに
DocValues があれば、代わりにそれらのドキュメントの距離を全部測ります。最初の
その検索は、[geo の句の確認](#geodistancequery--geoboundingboxquery)と同じく、
フィールドの DocValues の列を全部読みます。最も遅いのは、句にマッチするドキュメントが
多いのに、地点の近くには無い検索です（東京駅に近い、東京以外のレストランなど）。
この検索の時間は、ドキュメントの数とともに増えます。

近い順のクエリを含む検索は、インデックス全体からドキュメントを選んだあと、
セグメントごとではなくインデックス全体を検索します。要求の時間の上限と取り消しは、
選ぶ処理も止めます。[部分の結果](../../laurus/engine.md#部分の結果)を許す検索は、
それまでに見つけた近いドキュメントを残します。ただし、`MustNot` 句では残しません。

`indexed = false, stored = true` のフィールドには BKD tree がありません。その場合は、
句にマッチするすべてのドキュメントの点を、保存済みドキュメントから読みます。

### Geo3dDistanceQuery / Geo3dBoundingBoxQuery / Geo3dNearestQuery

3 種類のクエリが、ECEF 直交座標（メートル）にバックアップされた 3D の
`Geo3d` フィールドを対象とします。高度が意味を持つ用途や、2D の `Geo`
フィールドでは極特異点が問題になるケースで使ってください。座標系・WGS84
変換ヘルパー・実例については [3D 地理検索](../geo3d.md) を参照してください。

```rust
use laurus::GeoEcefPoint;
use laurus::lexical::query::geo3d::{
    Geo3dDistanceQuery, Geo3dBoundingBoxQuery, Geo3dNearestQuery,
};

let centre = GeoEcefPoint::new(-3_955_182.0, 3_350_553.0, 3_700_276.0);

// 球: `centre` から 5 km 以内のドキュメント
let q = Geo3dDistanceQuery::new("position", centre, 5_000.0);

// 軸並行 3D バウンディングボックス（コンストラクタが軸ごとに min ≤ max を検証）
let min = GeoEcefPoint::new(-4_000_000.0, 3_300_000.0, 3_650_000.0);
let max = GeoEcefPoint::new(-3_900_000.0, 3_400_000.0, 3_750_000.0);
let q = Geo3dBoundingBoxQuery::new("position", min, max)?;

// k-NN: 最も近い 10 件。1,000 km より遠いものは含まない
let q = Geo3dNearestQuery::new("position", centre, 10)
    .with_max_radius(1_000_000.0);
```

| クエリ | スコア |
| :--- | :--- |
| `Geo3dDistanceQuery` | `1 - distance / radius` を `[0, 1]` にクランプ |
| `Geo3dBoundingBoxQuery` | マッチした全ドキュメントで定数 `1.0` |
| `Geo3dNearestQuery` | `1 / (1 + distance / 1000)`。中心で `1.0`、1 km で `0.5` |

geo3d クエリはフィールドがインデックスされていること（`indexed = true`、
デフォルト）を必要とします。これらはフィールドの BKD tree を必要とし、
BKD tree を持たないセグメントからはヒットを返しません — 3D クエリには
保存済みドキュメントへのフォールバックはありません。Boolean クエリでは、
`Geo3dDistanceQuery` と `Geo3dBoundingBoxQuery` は、より絞り込む句の
ドキュメントを、tree のあるセグメントで DocValues から確かめることが
あります。[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery) を参照してください。

`Geo3dNearestQuery` は、ほかの句と並べると、[GeoNearestQuery](#geonearestquery) と
同じ規則と同じ方法で、それらの句に合うドキュメントの中から `k` 件を選びます
（Issue #2142）。

### Geo3dPolylineQuery

`Geo3d` フィールドの点が、頂点を順につないだ線分から指定の距離以内にある
ドキュメントにマッチします。飛行経路、トンネル、ケーブルの近くを探すときに
使います（Issue #1596）。

```rust
use laurus::lexical::query::geo3d::{Geo3dPolyline, Geo3dPolylineQuery};
use laurus::util::ecef::wgs84_to_ecef;

// 高度 1,000 m の飛行経路から 500 m 以内
let path = Geo3dPolyline::new(vec![
    wgs84_to_ecef(35.0, 139.0, 1_000.0),
    wgs84_to_ecef(35.4, 139.6, 1_000.0),
])?;
let query = Geo3dPolylineQuery::new("position", path, 500.0);
```

距離は ECEF のユークリッド距離で、点数は `Geo3dDistanceQuery` と同じく、
ドキュメントの最も近い点による `1 - distance / radius`（`[0, 1]` に収める）
です。頂点が 1 つなら `Geo3dDistanceQuery` と同じドキュメントと点数に
なります。辺は弦なので、地表の 2 点を結ぶ辺は地表より下を通り、長さ `L` の
辺の中ほどで約 `L² / 8R` 沈みます（100 km で 196 m、1,000 km で約 20 km）。
長い距離を地表に沿わせたい経路には、頂点を増やすか、`Geo` フィールドと
`GeoPolylineQuery` を使います。`Geo3dPolyline::new` は 1 つ以上の頂点を
受け（同じ頂点が続いてもよい）、NaN と無限大の座標を拒否します。ほかの 3D
クエリと同じくフィールドの BKD ツリーだけを読み、どの線分も、距離だけ四方に
広げたセルと交わらなければ、そのセルを刈ります。線分は箱の木に入れてあるので、
セルと点は近くの線分だけを調べ、結果は全部の線分を調べるときと同じです
（Issue #1783）。Boolean クエリでは、より絞り込む句のドキュメントを
DocValues から確かめることがあります。
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery) を参照してください。

### Geo3dPolygonQuery

`Geo3d` フィールドの点の、地球の中心から見た方向が、地表の穴あきの多角形の
内側にあるドキュメントに、高さによらずマッチします（Issue #1761）。

```rust
use laurus::lexical::query::geo3d::{Geo3dPolygon, Geo3dPolygonQuery};
use laurus::util::ecef::wgs84_to_ecef;

let ring = |points: &[(f64, f64)]| {
    points
        .iter()
        .map(|&(lat, lon)| wgs84_to_ecef(lat, lon, 0.0))
        .collect::<Vec<_>>()
};
// 四角形と、四角形の穴。ring は閉じても閉じなくてもよい
let polygon = Geo3dPolygon::new(
    ring(&[(35.0, 139.0), (35.0, 140.0), (36.0, 140.0), (36.0, 139.0)]),
    vec![ring(&[(35.4, 139.4), (35.4, 139.6), (35.6, 139.6), (35.6, 139.4)])],
)?;
let query = Geo3dPolygonQuery::new("position", polygon);
```

頂点は ECEF の点で、中心から見た方向だけを使います。辺は、Lucene の spatial3d
と同じく、中心と辺の 2 頂点を通る平面の上にあります。そのため、辺が緯度経度の
上の直線になる、同じ緯度経度の `GeoPolygon` とは辺がずれ、北緯 35 度の緯線に
沿う 100 km の辺の中ほどで 137 m 離れます。地表から高い点ほど、中心からの
方向と法線がずれる分だけ、境界が真上からずれます。北緯 45 度で、高さ 10 km
なら 34 m、400 km なら 1.26 km です。外周の辺や頂点の上の点はマッチし、穴の
辺や頂点の上の点はマッチせず、どのヒットも `GeoPolygonQuery` と同じく boost
で採点します。多角形は半球に収まる必要があり、極を囲む多角形や日付変更線を
またぐ多角形も特別な扱いは要りません。ほかの 3D クエリと同じくフィールドの
BKD ツリーだけを読みます。セルの角を、どの辺も直線になる平面に中心から射影
し、多角形の内側にあるセルは丸ごと取ります。Boolean クエリでは、より
絞り込む句のドキュメントを DocValues から確かめることがあります。
[GeoDistanceQuery / GeoBoundingBoxQuery](#geodistancequery--geoboundingboxquery) を参照してください。詳しくは
[3D 地理検索](../geo3d.md) を参照してください。

### SpanQuery

ドキュメント内のタームの近接度に基づいてマッチングします。`SpanTermQuery` と `SpanNearQuery` を使用して近接クエリを構築します。

```rust
use laurus::lexical::query::span::{SpanQuery, SpanQueryWrapper, SpanTermQuery, SpanNearQuery};

// Find documents where "quick" appears near "fox" (within 3 positions)
let near = SpanNearQuery::new(
    "body",
    vec![
        Box::new(SpanTermQuery::new("body", "quick")) as Box<dyn SpanQuery>,
        Box::new(SpanTermQuery::new("body", "fox")) as Box<dyn SpanQuery>,
    ],
    3,    // slop (max distance between terms)
    true, // in_order (terms must appear in order)
);

// The query to search: a SpanQueryWrapper, which carries the boost
let query = SpanQueryWrapper::new(Box::new(near)).boost(2.0);
```

span クエリは `SpanQueryWrapper` で包んで検索し、ブーストもそこに付けます。このブーストはスコアに掛かります。中の span クエリ（`SpanTermQuery`、`SpanNearQuery`、`SpanContainingQuery`、`SpanWithinQuery`）は、位置を出すだけなので、Lucene と同じく自分のブーストを持ちません。これらには何も変えない `boost` の setter がありましたが、Issue #1569 で削除しました。

ドキュメントのスコアは、span の数にブーストを掛けた値です。scorer は span を前もって数えないので、Lucene の span の scorer と同じく、スコアの上限を示しません（ブーストが 0 のときだけ上限 0 を示します）。そのため、span クエリをスコアに含む上位 k 件の検索では、スコアの上限が k 番目のスコアより低いことを理由にドキュメントを飛ばせません（Issue #1936）。

## スコアリング

Lexical 検索結果は **BM25** を使用してスコアリングされます。スコアは、ドキュメントがクエリに対してどの程度関連性があるかを反映します。

- ドキュメント内のターム頻度が高いほどスコアが上昇する
- インデックス全体でタームが希少なほどスコアが上昇する
- 短いドキュメントは長いドキュメントに対してブーストされる

ワイルドカード・プレフィックス・正規表現・範囲クエリは、代わりに定数スコアです。どのマッチもクエリのブーストの値になります。[`ConstantScoreQuery`](#constantscorequery) も、包むクエリによらず、どのマッチもそのブーストの値になります。

### フレーズのスコア

フレーズクエリも、Lucene や Tantivy と同じく BM25 でスコアリングされます（[#579](https://github.com/mosuka/laurus/issues/579)）。

- IDF は、フレーズの各位置の IDF の和です。1 つの位置に別のターム（語に重ねた同義語）があるときは、シノニムクエリがタームをまとめるのと同じく、そのうち最大のドキュメント頻度を持つ 1 つのタームとして数えます。
- ターム頻度は、ドキュメントの中のフレーズの頻度です。slop の範囲の一致は `1 / (1 + ずれ)` の重みで数えます。ずれは、一致の最後のタームが、完全一致なら終わる位置からどれだけ後ろにあるかです。完全一致の重みは 1 です。
- 長さは、タームと同じく、ドキュメント自身のフィールドの長さです。

IDF は、検索の前にインデックス全体で一度だけ求めます。そのため、IDF は、ドキュメントがどのセグメントにあるかによりません。フレーズに一致するドキュメントにもよらないので、フレーズは一致を前もって集めません。検索が候補を進むのに合わせて、その位置を確かめ、検索が飛ばした候補は読みません。Boolean クエリの中では、すべての句がそろうドキュメントだけを確かめます。例外は[二相の照合](#二相の照合)にあります。

複数語の同義語を通る引用符の値（グラフのフレーズ）も、同じ形でスコアリングされます。IDF は、道のうち IDF の和が最大のものです。インデックスに無いタームを通る道は、何にも一致しえないので除きます。slop の範囲の一致は、どれも 1 と数えます。1 つの場所に、ずれの違う道がいくつも完了しうるためです。

スコアが同じヒットは、内部ドキュメント ID の昇順（ドキュメントが書き込まれた順）に返ります。そのため、インデックスが変わらない間は、検索のページどうしが重なりません（Issue #1740）。

### フィールドブースト

特定のフィールドをブーストして関連性に影響を与えることができます。

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::search::searcher::LexicalSearchQuery;

let request = SearchRequestBuilder::new()
    .lexical_query(LexicalSearchQuery::Obj(Box::new(query)))
    .add_field_boost("title", 2.0)  // title matches count double
    .add_field_boost("body", 1.0)
    .build();
```

## Lexical 検索オプション（SearchRequestBuilder 経由）

Lexical 検索の動作パラメータは `SearchRequestBuilder` のメソッドで設定します。これらは `SearchRequest` の `lexical_options` フィールドに格納されます。

| オプション | デフォルト | 説明 |
| :--- | :--- | :--- |
| `field_boosts` | 空 | フィールドごとのスコア倍率。各倍率は有限で `0` 以上（`-0.0` は拒否）。`0` では一致した文書がスコア `0` で残る（`CombinedFields` のマルチフィールドクエリは今どおり `0` を拒否する） |
| `min_score` | 0.0 | 最小スコア閾値。有限でなければならない。検索は負のブーストを拒否するので、スコアは負にならず、負の閾値は `0.0` と同じ |
| `timeout_ms` | None | 検索の時間予算（ミリ秒、下記の注記を参照） |
| `parallel` | false | セグメント間の並列検索を有効にする |
| `sort_by` | `Score` | 関連性スコア、`_id` か保存されたフィールドの値（`asc` / `desc`）、または[距離](#距離によるソート)でソート。無いフィールド、保存しないフィールド、点やベクトルのフィールドは `InvalidArgument` で失敗する。Vector の部分がある検索で使えるのは `Score` だけで、ほかは `InvalidArgument` で失敗する |
| `highlight` | None | 各ヒットの `SearchResult::highlights` に含めるフィールドと設定（[ハイライト](../../laurus/highlighting.md)参照） |

フィールドの値でソートすると、昇順でも降順でも、値の無いドキュメントが最後になります（Issue #2154）。
値の等しいドキュメントは、内部 ID の順、つまり書き込んだ順に並びます。以前のバージョンは、降順のとき、
値の無いドキュメントを先頭に置いていました。

フィールドソート検索（`sort_by: Field { .. }` と `Distance { .. }`）は常に全候補ドキュメントを走査します。
スコアソートで利用可能な block-max ベースの早期終了とは異なり、フィールドソートには早期終了が
ありません。これにより返るヒットは早期終了による近似ではなく真の top-K であることが保証され、
`track_total_hits` で総数を求めたときは、セグメントがいくつあっても上限より下の総数が正確になります。
スコアソートの検索も、上限に届くまで打ち切らないことで、上限まで正確に数えます
（[総ヒット数](../../laurus/engine.md#総ヒット数)参照）。

複数のセグメントを持つインデックスでは、スコアソートの検索はセグメントを並列に
（WebAssembly では順に）検索し、
どれかのセグメントが得た k 番目のスコアのうち最大のものを共有します。各セグメントは、
それに届かないドキュメントを飛ばします（[#1866](https://github.com/mosuka/laurus/issues/1866)）。
そのスコアと同点のドキュメントは飛ばさないので、返る top-K は共有しない場合と同じです。
ただし、`GeoNearestQuery` や `Geo3dNearestQuery` を含むクエリのように、セグメントごとに分けて一致を決められないクエリは、
セグメントごとではなくインデックス全体に対して検索します
（[#1869](https://github.com/mosuka/laurus/issues/1869)）。

この検索では、フィールドソートの検索（[#2051](https://github.com/mosuka/laurus/issues/2051)）も含めて、
呼び出したスレッド自身もセグメントを検索し、[rayon](https://docs.rs/rayon) の
グローバルスレッドプールのスレッドがそれを手伝います
（[#2043](https://github.com/mosuka/laurus/issues/2043)）。同時に走る検索はプールを分け合います。
それぞれが頼むスレッドの数は、プールのスレッド数から 1 を引き、走っているこの種の検索の数で割った値までです。
そのため、1 つだけの検索は、自分のスレッドを含めてプールと同じ数のスレッドを使います。
スレッドより多くの検索が同時に走るときは、それぞれが自分のスレッドだけで進みます。
プールの大きさは `RAYON_NUM_THREADS` で決まり、`1` にすると、検索は呼び出したスレッドだけを使います。

`timeout_ms` を設定すると、時間予算は検索の**実行中に協調的に**適用されます。スキャンループ
（マルチセグメント fanout の各セグメントを含む）が定期的に deadline をチェックし、予算を使い切った時点で
即座に中断してタイムアウトエラーを返します（従来のようにクエリを完走してから判定するのではありません）。
チェックはバッチ化されている（数千ドキュメント走査ごと）ため、`timeout_ms` 未設定時や予算内に収まる
通常ケースでは計測可能なオーバーヘッドはありません。
wildcard・prefix・regexp・fuzzy の語を展開する、field の語をたどる繰り返しも、数千の語ごとに
チェックします。エラーは `timeout_ms` を名指す `LaurusError::DeadlineExceeded`（gRPC では
`DEADLINE_EXCEEDED`、HTTP では 504）で、以前は `Index` のエラーでした
（[#1965](https://github.com/mosuka/laurus/issues/1965)）。engine の `search_with` は、時間の
上限か取り消しの旗で、lexical の部分だけでなく検索の全体を止めます
（[Engine](../../laurus/engine.md) を参照）。`allow_partial_results` を設定した要求は、
`timeout_ms` に達すると、誤りの代わりに走査が集めた hit を `partial` の印付きで受け取ります
（[#1980](https://github.com/mosuka/laurus/issues/1980)。[部分の結果](../../laurus/engine.md#部分の結果)
を参照）。

### ビルダーメソッド

`SearchRequestBuilder` を使用してクエリとオプションを設定します。

```rust
use laurus::SearchRequestBuilder;
use laurus::lexical::TermQuery;
use laurus::lexical::search::searcher::{LexicalSearchQuery, SortField, SortOrder};

let request = SearchRequestBuilder::new()
    .lexical_query(LexicalSearchQuery::Obj(Box::new(TermQuery::new("body", "rust"))))
    .lexical_min_score(0.5)
    .lexical_timeout_ms(5000)
    .lexical_parallel(true)
    .sort_by(SortField::Field { name: "date".to_string(), order: SortOrder::Desc })
    .add_field_boost("title", 2.0)
    .add_field_boost("body", 1.0)
    .limit(20)
    .build();
```

`.highlight(fields)` と `.highlight_config(config)` は各ヒットのハイライト済みフラグメントを要求します。詳細は[ハイライト](../../laurus/highlighting.md)を参照してください。

### 距離によるソート

`SortField::Distance` は、lexical 検索で一致したドキュメントを、`Geo` か `Geo3d` の
フィールドの点と基準点との距離で並べます（Issue #2143）。各ヒットは、自分の距離を
メートルで `SearchResult::distance` に持ちます。すべてのカフェを近い順に並べ、
それぞれがどれだけ離れているかを表示できます。

```rust
use laurus::{GeoPoint, SearchRequestBuilder, SortField, SortOrder};

let tokyo_station = GeoPoint::new(35.6812, 139.7671);
let request = SearchRequestBuilder::new()
    .query_dsl("category:cafe")
    .sort_by(SortField::Distance {
        field: "location".to_string(),
        center: tokyo_station.into(),
        order: SortOrder::Asc, // 近い順
    })
    .build();
for hit in engine.search(request).await?.results {
    if let Some(meters) = hit.distance {
        println!("{}: {meters:.0} m", hit.id);
    }
}
```

- `Geo` フィールドの距離は、`GeoDistanceQuery` と同じ、球面に沿った距離です。
  基準点は `GeoPoint` で渡します。`Geo3d` フィールドの距離は、`GeoEcefPoint`
  で渡した基準点からの直線距離です。
- 複数の点を持つドキュメントは、昇順でも降順でも、最も近い点で測ります。
- 点の無いドキュメントは、昇順でも降順でも最後になり、距離を持ちません。
- 同じ距離のドキュメントは、内部のドキュメント ID の順、つまり書き込んだ順に並びます。

並べ替えずに距離だけを受け取るには、`.distance("location", tokyo_station)` を
指定します。Vector 検索とハイブリッド検索を含む、どの種類の検索でも使えて、順位は
変わりません。両方を指定すると、ヒットは `.distance` で求めた距離を持ちます。

フィールドが `stored` の点のフィールドでないとき、基準点がもう一方の種類のとき、
基準点が緯度・経度の範囲の外か有限でないとき、検索は始まる前に `InvalidArgument` で
失敗します。`Geo` と `Geo3d` のフィールドを**値**で並べる指定（`SortField::Field`）も
同じです。点そのものには順序が無いからです。以前は、`Geo` フィールドを緯度の順に
並べていました。

| 欲しいもの | 使うもの |
| :--- | :--- |
| 一致した中で最も近い `k` 件 | [GeoNearestQuery](#geonearestquery)。基準点の近くだけを読む |
| 一致したすべてを距離の順に、ページをめくりながら。または遠い順に | `SortField::Distance`。一致したすべてを測る |
| 半径の中で一致したもの | `GeoDistanceQuery`。並び順は距離によるソートで決める |

点はフィールドの DocValues から読みます。最初の検索が列全体を読み込みます。
`doc_values: false` のフィールドでは、代わりに、一致した各ドキュメントの保存された
内容を読むので、時間がかかります。

Rust API のほか、[gRPC](../../laurus-server/grpc_api.md#sortspec) と
[HTTP gateway](../../laurus-server/http_gateway.md#距離で並べる検索)、
[MCP の `search`・`search_batch` ツール](../../laurus-mcp/tools.md#並べ替えの例)、
[`laurus search --sort-by`](../../laurus-cli/commands.md#search)、
[Python](../../laurus-python/api_reference.md#sortby)・
[Node.js](../../laurus-nodejs/api_reference.md#並べ替えと距離)・
[Ruby](../../laurus-ruby/api_reference.md#sortby)・
[PHP](../../laurus-php/api_reference.md#sortby)・
[WASM](../../laurus-wasm/api_reference.md#並べ替えと距離) のバインディングでも
使えます。

## Query DSL の使用

プログラマティックにクエリを構築する代わりに、テキストベースの Query DSL を使用できます。

```rust
use laurus::lexical::LexicalQueryParser;
use laurus::analysis::analyzer::standard::StandardAnalyzer;
use std::sync::Arc;

let analyzer = Arc::new(StandardAnalyzer::default());
let parser = LexicalQueryParser::new(analyzer).with_default_field("body");

// Simple term
let query = parser.parse("rust")?;

// Boolean
let query = parser.parse("rust AND programming")?;

// Phrase
let query = parser.parse("\"machine learning\"")?;

// Field-specific
let query = parser.parse("title:rust AND body:programming")?;

// Fuzzy
let query = parser.parse("programing~2")?;

// Range
let query = parser.parse("year:[2020 TO 2024]")?;

// DateTime range (date-only bounds are midnight UTC)
let query = parser.parse("created_at:[2024-01-01 TO 2024-12-31]")?;
```

完全な構文リファレンスは [Query DSL](../query_dsl.md) を参照してください。

## フィルタ結果キャッシュ（Filter Result Cache）

テナント・カテゴリ・ステータスフラグなどの filter 句は、多数のリクエストで繰り返し
再利用されます。毎回ゼロから評価すると同じ posting list を何度も走査することになります。
laurus は filter がマッチする**ドキュメント ID の集合**をメモ化し、繰り返しの filter を
posting 走査ではなく単一のルックアップで済ませます。

- **スナップショット連動・自己無効化（snapshot-scoped, self-invalidating）。**
  キャッシュは reader 上に存在し、reader は `commit()` / `optimize()` / `refresh()` の
  たびに再構築されます。各 reader は point-in-time スナップショットなので、手動の無効化は
  不要です。インデックス変更後の次の検索は空のキャッシュから始まり、常にコミット済みの
  データを反映します。
- **スコア非依存（score-independent）。** filter は relevance に影響せずドキュメントを
  選別するだけなので、キャッシュ値は単なる doc-id 集合（Roaring ビットマップ）です。
  [ハイブリッド検索 / フィルタ検索](hybrid_search.md) の `filter_query` に使われ、
  lexical 側・vector 側の両方に供給されます。
- **BooleanQuery 内でも再利用。** `BooleanQuery` 内の `Occur::Filter` 句
  （例: `must(user_query).filter(tenant_filter)`）も、posting 再走査ではなくキャッシュから
  マッチ集合を取得します。マルチセグメント時の per-segment fanout 経路でも有効で、
  各セグメントはキャッシュの集合から自分が持つドキュメントだけを取り出します。
  Issue #1743 までは各セグメントが集合の全体を使っていたので、Must 句の無い filter の
  `BooleanQuery` は 1 つのドキュメントをセグメントの数だけ返し、`MustNot` 句はその
  セグメントのドキュメントしか除いていませんでした。
- **コピーせずに読む。** 検索はキャッシュにある集合をそのまま読み、集合の中の現在の位置
  だけを持ちます。キャッシュ済みの filter にかかる時間は、filter がマッチするドキュメントの
  数ではなく、検索が調べるドキュメントの数で決まります。各セグメントが集合のドキュメントを
  いくつ持つかは一度だけ数えて、同じメモリの上限の中で集合と一緒に持ちます。
  Issue #2128 までは、検索のたびに集合のドキュメントを先にコピーしていました。
- **キャッシュを引くのは検索ごとに 1 回。** 複数のセグメントの検索は、filter の集合を
  キャッシュから 1 回だけ引いて、全部のセグメントで共有します。同時に始まったセグメント
  だけは、それぞれが引くことがあります。共有するのは 1 つの検索で 4 つの filter までで、
  それを超えた filter の集合は各セグメントが引きます。キャッシュのロックは全部の検索で
  1 つなので、各セグメントが引いていた Issue #2131 までは、小さなセグメントが多いと、
  同時に走る検索が互いを待っていました。
- **取り損ねたときの計算は 1 回。** per-segment fanout の検索の最初の 1 回では、
  各セグメントが同時にキャッシュを取り損ねます。最初の 1 つがインデックス全体で集合を
  計算してキャッシュに入れ、ほかのセグメントは、計算を待たずに自分のドキュメントで
  filter をマッチします。Issue #1884 までは、取り損ねた
  セグメントのすべてが集合の全体を計算していたので、8 スレッドの最初の検索では集合を
  最大 8 回計算していました。
- **構造的に安全（safe by construction）。** canonical なキーを持つクエリのみキャッシュ
  されます。Term・Phrase・Prefix・Wildcard・Regexp・Fuzzy・Range・Geo・Geo3d クエリは
  キャッシュ可能で、キャッシュ可能な句のみで構成され、かつ少なくとも 1 つの正句
  （Must / Should / Filter）を持つ BooleanQuery も同様です。正句のない BooleanQuery・
  Span クエリ・マルチフィールドクエリは毎回新規評価され（キャッシュされず）、結果は常に
  正しくなります。`ConstantScoreQuery` は、同じ文書にマッチするので、包むクエリと
  同じキーを使います。

- **メモリの上限。** 集合とキーが使うヒープは、スナップショットあたり
  `max_filter_cache_memory` バイトまでです（デフォルトは 128 MiB）。新しい集合を入れる
  場所が足りなければ、最後に使われてから最も長く経った集合から捨てます。上限より大きい
  集合はキャッシュせず、その集合の場所を空けるためにほかの集合を捨てることもありません。
  キーだけを残し、その filter は、キャッシュが無いときと同じく、各セグメントが自分の
  ドキュメントでマッチします。
  Issue #2101 までは、集合の大きさによらず、エントリの数だけを制限していました。

集合の大きさは、インデックスのドキュメント数と、filter がマッチする数で決まります。
マッチ 1 件につき約 2 バイトで、最大でもドキュメント 1 件につき約 1 ビットです。
マッチするドキュメントがインデックス全体に散らばっている場合、デフォルトの上限に入る
filter の数の目安は次のとおりです。

| インデックスのドキュメント数 | 1% にマッチする filter | 6% 以上にマッチする filter |
| --- | --- | --- |
| 1,000,000 | 6,300 | 1,000 |
| 10,000,000 | 650 | 106 |
| 100,000,000 | 65 | 10 |

検索で繰り返し使う filter の合計が上限に収まらないと、同じ filter を何度も評価し直します。
現在時刻を含む「1 時間前より新しい」のように検索のたびに変わる filter は、キャッシュに
ヒットしないうえに、ほかの filter の場所を使います。境界の値を分単位に丸めるなどして、
複数の検索で同じ filter になるようにしてください。

キャッシュはデフォルトで有効です。上限を上げたり、キャッシュを無効にしたりできます。無効に
すると、filter 句は検索のたびに各セグメントの posting で評価されます。`Engine` では
[`query_cache_limits`](../../laurus/engine.md#クエリのキャッシュの上限) で設定します。

```rust
use laurus::{Engine, QueryCacheLimits};

let engine = Engine::builder(storage, schema)
    .query_cache_limits(QueryCacheLimits {
        max_filter_cache_memory: 512 * 1024 * 1024, // バイト数。0 で無効化
        ..QueryCacheLimits::default()
    })
    .build()
    .await?;
```

`LexicalStore` を直接使う場合は、インデックス設定で指定します。

```rust
use laurus::lexical::store::config::LexicalIndexConfig;

let config = LexicalIndexConfig::builder()
    .max_filter_cache_memory(512 * 1024 * 1024) // スナップショットあたりのバイト数。0 で無効化
    .build();
```

サーバーは [`[index.query_cache]`](../../laurus-server/configuration.md#indexquery_cache-セクション)、
`laurus serve` と [`laurus repl`](../../laurus-cli/commands.md#repl) は `--max-filter-cache-memory` で
設定します。言語バインディングでは、インデックスを開くときに `QueryCacheLimits` で渡します。各言語の
API リファレンスを参照してください。

## パース済みクエリキャッシュ（Parsed Query Cache）

DSL 文字列での検索（`SearchRequest::from_dsl` や `LexicalSearchQuery::Dsl`）は、毎回 pest
文法でパースし、語を analyzer で再トークン化します。オートコンプリートや人気クエリでは同じ
文字列が繰り返されるため、laurus は `DSL 文字列 → パース済みクエリ` をメモ化します。繰り返し
の DSL 文字列は一度だけパースされ、以降は再利用されます（パース済みクエリツリーの安価な複製）。

フィルタキャッシュと同様に**スナップショット連動**です。キャッシュは searcher 上に存在し、
`commit()` / `optimize()` / `refresh()` のたびに再構築されます。analyzer と default fields は
その searcher で固定なので DSL 文字列のみがキーになり、スキーマ/analyzer 変更時は空の新しい
キャッシュになります。デフォルトで有効。インデックス設定で調整・無効化できます。

```rust
use laurus::lexical::store::config::LexicalIndexConfig;

let config = LexicalIndexConfig::builder()
    .parsed_query_cache_capacity(2048) // スナップショットあたりのエントリ数。0 で無効化
    .build();
```

## Posting キャッシュ（Posting Cache）

語の評価は、各セグメントで posting list を開くことから始まります。セグメントの辞書で語を引き、
リストの directory を辞書と照らして検査します
（[Posting List をブロックごとに読む](../indexing/lexical_indexing.md#posting-list-をブロックごとに読む)を参照）。
メモリマップしていないセグメントでは、その前にリストをストレージから読みます。クラウド/リモート
ストレージでは、この読み込みが支配的になります。各セグメントリーダーは開いた posting list を
キャッシュするので、スナップショット内の同一 `(field, term)` 参照では、これらを繰り返しません。

検索がデコードしたブロックは、キャッシュに残しません。検索はそれぞれ、着いたブロックを、セグメントの
削除を当てながら自分のバッファにデコードします。デコードしたブロックは 1 つで 1 KB 以上になり、
残しておくよりデコードし直すほうが速く済みます。Issue #2116 まではデコードしたブロックも残していて、
880 万ドキュメントの 1 セグメントに対する OR は、キャッシュがあるほうが遅くなっていました。

セグメントリーダーの削除は生存中に変わらないので、キャッシュ済みリストは常にその削除と整合
します。commit がセグメントを変えなければリーダーはそのまま使われ、キャッシュも残ります。削除が
変わったセグメントには、空キャッシュの新しいセグメントリーダーが作られます（[commit 後の読み込み](../indexing/lexical_indexing.md#commit-後の読み込み)
を参照）。キャッシュは **byte-budget で上限制御**され、予算超過で least-recently-used リストを
退避し、予算全体より大きい単一リストは残しません。

キャッシュを使うのは検索だけです。id によるドキュメントの取得・置き換え・削除は、id の
posting list をキャッシュを通さずに読みます。同じ id を 2 度引くことはまれで、大量に処理すると、
検索が再利用するリストを追い出してしまうためです。

キャッシュはデフォルトで有効です。`max_cache_memory`（デフォルト 512 MiB）は、すべてのセグメントの
Posting キャッシュと、reader の [Term-info キャッシュ](#term-info-キャッシュterm-info-cache)が使う
メモリの合計の上限です。インデックスのセグメントがいくつあっても変わりません。Posting キャッシュは
その 7/8 を使います。半分は全セグメントに均等に、残りの半分はドキュメント数に比例して分けます。
commit や merge でセグメントが変わると、分け方も変わります。残ったセグメントのキャッシュは、新しい
取り分に収まるリストを持ち続けます。

Issue #2105 までは、キャッシュの 1 つずつが 128 MiB の予算を持っていました。使うメモリは、
100 セグメントのインデックスで最大 12.6 GiB、1 セグメントのインデックスで最大 256 MiB でした。
そのため、1〜2 セグメントのインデックスは、デフォルトで以前より多くのメモリを使うことがあります。
多すぎる場合は、予算を下げてください。

メモリマップしたセグメントのリストは、ドキュメント数によらず、キャッシュの中で約 310 バイトになるので、
デフォルトの予算には約 1,500,000 個が入ります。メモリマップしていないセグメントのリストは、エンコード済みの
バイト列の分も使い、よく現れる語では数 MB 以上になることがあります。複数のセグメントに現れる語は、
それぞれのセグメントにリストを持ちます。検索が繰り返し使う語が予算に収まらないと、リストは再利用の前に
退避され、検索のたびに開き直すことになります。その場合は、予算を増やすか、`optimize()` でセグメントを
まとめてください。`Engine` では
[`query_cache_limits`](../../laurus/engine.md#クエリのキャッシュの上限) で設定します。

```rust
use laurus::{Engine, QueryCacheLimits};

let engine = Engine::builder(storage, schema)
    .query_cache_limits(QueryCacheLimits {
        max_cache_memory: 1024 * 1024 * 1024, // バイト数。インデックス全体の上限
        ..QueryCacheLimits::default()
    })
    .build()
    .await?;
```

`LexicalStore` を直接使う場合は、インデックス設定で制御します。

```rust
use laurus::lexical::store::config::LexicalIndexConfig;

let config = LexicalIndexConfig::builder()
    .enable_posting_cache(false) // Posting キャッシュだけを無効化
    .build();

let config = LexicalIndexConfig::builder()
    .max_cache_memory(1024 * 1024 * 1024) // または予算（バイト数。インデックス全体）を変更
    .build();
```

キャッシュは、しばらくの間、予算を超えることがあります。commit の後も前のスナップショットで検索が
続いている間は、そのスナップショットだけが持つセグメントのキャッシュが残るためです。

## Term-info キャッシュ（Term-Info Cache）

語のスコアの計算には、インデックス全体での統計が要ります。語を含むドキュメントの数、出現回数、
そして検索がドキュメントを読み飛ばすために使うスコアの上限です。これを集めるには、すべての
セグメントの term dictionary でその語を引きます。reader は、検索が引いた語の統計を保持するので、
スナップショット内の同一 `(field, term)` 参照は、このキャッシュを 1 度見るだけで済みます。
commit の後に作られる新しい reader のキャッシュは、空から始まります。

このキャッシュは、[Posting キャッシュ](#posting-キャッシュposting-cache)と分け合う予算
`max_cache_memory` の 1/8 を使います。Posting キャッシュが無効なら、全部を使います。使っている
ヒープが取り分を超えると、least-recently-used の語から退避します（Issue #2095）。短い語は約 280
バイトなので、デフォルトの予算には約 240,000 語が入ります。長い語は長い分だけ多く使います。1 つのセグメントにしかない語は、
含むドキュメントが 512 件を超えると、128 件ごとに 16 バイト多く使います。検索が繰り返し使う語が
予算に収まらないと、検索のたびに辞書を引き直すことになります。その場合は予算を増やしてください。
`max_cache_memory(0)` は、このキャッシュと Posting キャッシュの両方を無効にします。
`enable_posting_cache(false)` では、このキャッシュは有効なままです。

## 次のステップ

- 意味的類似性検索: [Vector 検索](vector_search.md)
- Lexical + Vector の組み合わせ: [ハイブリッド検索](hybrid_search.md)
- chunk に分けた文書を 1 回ずつ返す: [検索結果のグループ化](result_grouping.md)
- DSL の完全な構文リファレンス: [Query DSL](../query_dsl.md)
