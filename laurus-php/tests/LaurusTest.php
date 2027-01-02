<?php

declare(strict_types=1);

use PHPUnit\Framework\TestCase;

/**
 * Basic integration tests for the laurus PHP binding.
 */
class LaurusTest extends TestCase
{
    // ── Helpers ──────────────────────────────────────────────────────────

    /**
     * Return a fresh in-memory index with two indexed documents.
     */
    private function createIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addTextField("body");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "Introduction to Rust", "body" => "Systems programming language."]);
        $idx->putDocument("doc2", ["title" => "Python for Data Science", "body" => "Data analysis with Python."]);
        $idx->commit();
        return $idx;
    }

    /**
     * Return an in-memory HNSW index with two indexed documents.
     */
    private function createVectorIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addHnswField("embedding", 4);
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "Rust", "embedding" => [0.1, 0.2, 0.3, 0.4]]);
        $idx->putDocument("doc2", ["title" => "Python", "embedding" => [0.9, 0.8, 0.7, 0.6]]);
        $idx->commit();
        return $idx;
    }

    /**
     * Return an in-memory index with a Geo3d-typed `position` field.
     *
     * Coordinates are precomputed ECEF values (in meters) for well-known
     * landmarks, produced offline via `wgs84_to_ecef(lat, lon, height)`.
     */
    private function createGeo3dIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("name");
        $schema->addGeo3dField("position");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("tokyo_tower", [
            "name" => "Tokyo Tower",
            "position" => ["x" => -3955182.0, "y" => 3350553.0, "z" => 3700276.0],
        ]);
        $idx->putDocument("tokyo_skytree", [
            "name" => "Tokyo Skytree",
            "position" => ["x" => -3961178.0, "y" => 3346187.0, "z" => 3702490.0],
        ]);
        $idx->putDocument("mt_fuji", [
            "name" => "Mt. Fuji summit",
            "position" => ["x" => -3916073.0, "y" => 3437037.0, "z" => 3672751.0],
        ]);
        $idx->putDocument("sydney", [
            "name" => "Sydney Opera House",
            "position" => ["x" => -4646847.0, "y" => 2553022.0, "z" => -3534121.0],
        ]);
        $idx->commit();
        return $idx;
    }

    // ── Index creation ──────────────────────────────────────────────────

    public function testIndexMemory(): void
    {
        $idx = new Laurus\Index();
        $this->assertNotNull($idx);
    }

    public function testIndexWithSchema(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema);
        $this->assertNotNull($idx);
    }

    // ── Document CRUD ───────────────────────────────────────────────────

    public function testPutAndGetDocument(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "Hello"]);
        $idx->commit();
        $docs = $idx->getDocuments("doc1");
        $this->assertCount(1, $docs);
    }

    /** Issue #2156: a number of 16 or 17 digits came back as its neighbor. */
    public function testDecimalsComeBackExactly(): void
    {
        $prices = [12.968354728526421, 19.070108114860318, -13.953523991325989];
        $idx = new Laurus\Index();
        foreach ($prices as $i => $price) {
            $idx->putDocument((string) $i, ["price" => $price]);
        }
        $idx->commit();
        $returned = [];
        foreach (array_keys($prices) as $i) {
            $returned[] = $idx->getDocuments((string) $i)[0]["price"];
        }
        $this->assertSame($prices, $returned);
    }

    public function testPutReplacesExisting(): void
    {
        $idx = $this->createIndex();
        $idx->putDocument("doc1", ["title" => "Updated"]);
        $idx->commit();
        $docs = $idx->getDocuments("doc1");
        $this->assertCount(1, $docs);
    }

    public function testAddDocumentAppends(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema);
        $idx->addDocument("doc1", ["title" => "Chunk 1"]);
        $idx->addDocument("doc1", ["title" => "Chunk 2"]);
        $docs = $idx->getDocuments("doc1");
        $this->assertCount(2, $docs);
    }

    public function testDeleteDocuments(): void
    {
        $idx = $this->createIndex();
        $idx->deleteDocuments("doc1");
        $idx->commit();
        $docs = $idx->getDocuments("doc1");
        $this->assertCount(0, $docs);
    }

    public function testGetUnknownId(): void
    {
        $idx = $this->createIndex();
        $docs = $idx->getDocuments("unknown");
        $this->assertCount(0, $docs);
    }

    // ── Batch ingestion (#866) ───────────────────────────────────────────

    public function testPutDocumentsEmptyBatchIsNoop(): void
    {
        $idx = new Laurus\Index();
        $idx->putDocuments([]);
        $idx->addDocuments([]);
        $idx->commit();
        $this->assertEquals(0, $idx->stats()["documentCount"]);
    }

    public function testPutDocumentsAppliesAndDedupes(): void
    {
        $idx = new Laurus\Index();
        $idx->putDocuments([
            ["doc1", ["title" => "One"]],
            ["doc2", ["title" => "Two"]],
            ["doc1", ["title" => "One v2"]], // duplicate id: last wins
        ]);
        $idx->commit();

        $this->assertEquals(2, $idx->stats()["documentCount"]);
        $docs = $idx->getDocuments("doc1");
        $this->assertCount(1, $docs);
        $this->assertEquals("One v2", $docs[0]["title"]);
    }

    public function testAddDocumentsAccumulatesChunks(): void
    {
        $idx = new Laurus\Index();
        $idx->addDocuments([
            ["doc", ["title" => "chunk 0"]],
            ["doc", ["title" => "chunk 1"]],
        ]);
        $idx->commit();

        $this->assertCount(2, $idx->getDocuments("doc"));
    }

    /**
     * Issue #1627: a document the engine rejects fails the batch with the
     * \ValueError the same document throws alone (it was an \Exception),
     * the message naming its position and id.
     */
    public function testBatchThrowsTheExceptionOfTheFailingDocument(): void
    {
        foreach (["putDocuments", "addDocuments"] as $method) {
            $idx = new Laurus\Index();
            $single = null;
            try {
                $idx->putDocument("b", ["_x" => "v"]);
            } catch (\ValueError $e) {
                $single = $e->getMessage();
            }
            $this->assertNotNull($single, "putDocument() must throw a ValueError");

            try {
                $idx->{$method}([["a", ["title" => "a"]], ["b", ["_x" => "v"]]]);
                $this->fail("{$method}() must throw a ValueError");
            } catch (\ValueError $e) {
                $this->assertStringContainsString("doc 1 (id 'b')", $e->getMessage(), $method);
                $this->assertStringEndsWith($single, $e->getMessage(), $method);
            }
        }
    }

    /**
     * Issue #1630: a document whose content cannot be converted fails the
     * batch with the exception putDocument() throws for it (a \TypeError
     * for an object; it was an \Exception), its message starting with the
     * document's position.
     */
    public function testBatchNamesTheDocumentThatCannotBeConverted(): void
    {
        foreach (["putDocuments", "addDocuments"] as $method) {
            $idx = new Laurus\Index();
            $single = null;
            try {
                $idx->putDocument("b", ["x" => new \stdClass()]);
            } catch (\Throwable $e) {
                $single = $e;
            }
            $this->assertInstanceOf(\TypeError::class, $single, "putDocument() must throw a TypeError");

            try {
                $idx->{$method}([["a", ["title" => "a"]], ["b", ["x" => new \stdClass()]]]);
                $this->fail("{$method}() must throw");
            } catch (\Throwable $e) {
                $this->assertSame(get_class($single), get_class($e), $method);
                $this->assertSame("documents[1]: {$single->getMessage()}", $e->getMessage(), $method);
            }
        }
    }

    /**
     * Issue #1630: a malformed pair throws \TypeError for a wrong type and
     * \ValueError for the wrong number of elements (it was an \Exception),
     * naming its position.
     */
    public function testBatchRejectsAMalformedPair(): void
    {
        $cases = [
            "not a pair" => ["x", \TypeError::class, "documents[1]: expected an [id, doc] pair"],
            "one element" => [["b"], \ValueError::class,
                "documents[1]: expected a 2-element [id, doc] pair, got 1 elements"],
            "three elements" => [["b", [], 1], \ValueError::class,
                "documents[1]: expected a 2-element [id, doc] pair, got 3 elements"],
            "id not a string" => [[[], []], \TypeError::class, "documents[1]: id must be a string"],
            "document not an array" => [["b", "x"], \TypeError::class,
                "documents[1]: document must be an array"],
        ];
        foreach ($cases as $label => [$entry, $class, $message]) {
            $idx = new Laurus\Index();
            try {
                $idx->putDocuments([["a", ["title" => "a"]], $entry]);
                $this->fail("{$label}: putDocuments() must throw");
            } catch (\Throwable $e) {
                $this->assertSame($class, get_class($e), $label);
                $this->assertSame($message, $e->getMessage(), $label);
            }
        }
    }

    /**
     * Issue #1630: a value or key of the wrong type throws \TypeError, and a
     * wrong value \ValueError, where both were an \Exception.
     */
    public function testPutDocumentThrowsTypeOrValueErrorForAValueItCannotConvert(): void
    {
        $cases = [
            "an object" => [["x" => new \stdClass()], \TypeError::class],
            "an integer key" => [["t" => "x", 5 => "y"], \TypeError::class],
            "a non-numeric element" => [["n" => [1, "a"]], \TypeError::class],
            "a geo point out of range" => [["loc" => ["lat" => 100.0, "lon" => 0.0]], \ValueError::class],
            "mixed 2D and 3D geo points" => [
                ["g" => [["lat" => 1.0, "lon" => 2.0], ["x" => 1.0, "y" => 2.0, "z" => 3.0]]],
                \ValueError::class,
            ],
        ];
        foreach ($cases as $label => [$doc, $class]) {
            $idx = new Laurus\Index();
            try {
                $idx->putDocument("b", $doc);
                $this->fail("{$label}: putDocument() must throw");
            } catch (\Throwable $e) {
                $this->assertSame($class, get_class($e), "{$label}: {$e->getMessage()}");
            }
        }
    }

    // ── Statistics ───────────────────────────────────────────────────────

    public function testDocumentCount(): void
    {
        $idx = $this->createIndex();
        $stats = $idx->stats();
        $this->assertEquals(2, $stats["documentCount"]);
    }

    public function testVectorFieldStats(): void
    {
        $idx = $this->createVectorIndex();
        $stats = $idx->stats();
        $this->assertEquals(2, $stats["documentCount"]);
        $this->assertArrayHasKey("embedding", $stats["vectorFields"]);
        $this->assertEquals(4, $stats["vectorFields"]["embedding"]["dimension"]);
    }

    // ── Lexical search ──────────────────────────────────────────────────

    public function testSearchDsl(): void
    {
        $idx = $this->createIndex();
        $results = $idx->search("title:rust")->getResults();
        $this->assertCount(1, $results);
        $this->assertEquals("doc1", $results[0]->getId());
        $this->assertGreaterThan(0, $results[0]->getScore());
    }

    public function testSearchTermQuery(): void
    {
        $idx = $this->createIndex();
        $q = new Laurus\TermQuery("title", "python");
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
        $this->assertEquals("doc2", $results[0]->getId());
    }

    public function testSearchWithLimit(): void
    {
        $idx = $this->createIndex();
        $results = $idx->search("title:rust OR title:python", 1)->getResults();
        $this->assertCount(1, $results);
    }

    public function testSearchWithOffset(): void
    {
        $idx = $this->createIndex();
        $all = $idx->search("title:rust OR title:python", 10)->getResults();
        $offset = $idx->search("title:rust OR title:python", 10, 1)->getResults();
        $this->assertCount(count($all) - 1, $offset);
    }

    public function testSearchNoResults(): void
    {
        $idx = $this->createIndex();
        $results = $idx->search("title:nonexistent")->getResults();
        $this->assertCount(0, $results);
    }

    public function testSearchUnknownFieldThrowsValueError(): void
    {
        // Issue #1253: a typo'd field name is the caller's mistake.
        $idx = $this->createIndex();
        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches('/unknown field/');
        $idx->search("nope:rust");
    }

    // ── Query types ─────────────────────────────────────────────────────

    public function testPhraseQuery(): void
    {
        $idx = $this->createIndex();
        $q = new Laurus\PhraseQuery("body", ["systems", "programming"]);
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
    }

    public function testFuzzyQuery(): void
    {
        $idx = $this->createIndex();
        $q = new Laurus\FuzzyQuery("title", "rast");
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
    }

    /**
     * Issue #1384: the documented parameter names work as named arguments.
     */
    public function testFuzzyQueryAcceptsNamedArguments(): void
    {
        $idx = $this->createIndex();
        // "rast" is one edit away from "rust", so only the default (2) or 1 finds it.
        $exact = new Laurus\FuzzyQuery(field: "title", term: "rast", maxEdits: 0);
        $this->assertCount(0, $idx->search($exact)->getResults());
        $oneEdit = new Laurus\FuzzyQuery(field: "title", term: "rast", maxEdits: 1);
        $this->assertSame(["doc1"], $this->idsOf($idx->search($oneEdit)->getResults()));
    }

    /**
     * Issue #1590: these parameters were cast with `as u32`, so -1 became
     * 4294967295 and 4294967296 became 0. A value outside 0..=4294967295 now
     * throws a ValueError naming the parameter, while both ends still build.
     */
    public function testUnsignedQueryParametersRejectAValueOutsideU32(): void
    {
        $term = Laurus\SpanQuery::term("body", "quick");
        $builders = [
            "FuzzyQuery: maxEdits" => fn(int $v) => new Laurus\FuzzyQuery("title", "rast", $v),
            "Geo3dNearestQuery::kNearest: k" =>
                fn(int $v) => Laurus\Geo3dNearestQuery::kNearest("position", 0.0, 0.0, 0.0, $v),
            "GeoNearestQuery::kNearest: k" =>
                fn(int $v) => Laurus\GeoNearestQuery::kNearest("location", 0.0, 0.0, $v),
            "SpanQuery::near: slop" => fn(int $v) => Laurus\SpanQuery::near("body", ["quick", "fox"], $v),
            "SpanQuery::nearSpans: slop" => fn(int $v) => Laurus\SpanQuery::nearSpans("body", [$term, $term], $v),
            "SpanQuery::within: distance" => fn(int $v) => Laurus\SpanQuery::within("body", $term, $term, $v),
        ];
        $wrong = [];
        foreach ($builders as $param => $build) {
            foreach ([-1, 4294967296, PHP_INT_MIN, PHP_INT_MAX] as $value) {
                try {
                    $build($value);
                    $wrong[] = "$param $value: no error";
                } catch (\ValueError $e) {
                    $expected = "$param must be between 0 and 4294967295, got $value";
                    if ($e->getMessage() !== $expected) {
                        $wrong[] = "$param $value: " . $e->getMessage();
                    }
                }
            }
            foreach ([0, 4294967295] as $value) {
                try {
                    $build($value);
                } catch (\Throwable $e) {
                    $wrong[] = "$param $value: " . $e->getMessage();
                }
            }
        }
        $this->assertSame([], $wrong);
    }

    public function testBooleanQuery(): void
    {
        $idx = $this->createIndex();
        $bq = new Laurus\BooleanQuery();
        $bq->must(new Laurus\TermQuery("title", "rust"));
        $bq->mustNot(new Laurus\TermQuery("title", "python"));
        $results = $idx->search($bq)->getResults();
        $this->assertCount(1, $results);
        $this->assertEquals("doc1", $results[0]->getId());
    }

    public function testWildcardQuery(): void
    {
        $idx = $this->createIndex();
        $q = new Laurus\WildcardQuery("title", "ru*");
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
    }

    // ── Multi-valued numeric arrays (Issue #1178) ────────────────────────
    //
    // `zval_to_data_value` used to turn every sequential array into
    // `DataValue::Vector`, which the core's multi-valued integer/float
    // coercion rejects — so a `multi_valued` field could be read from PHP
    // but never written from it. Arrays now arrive as Int64Array (all int)
    // or Float64Array (otherwise numeric).

    private function indexWithIntegerField(bool $multiValued): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        // (name, stored, indexed, multiValued)
        $schema->addIntegerField("tags", true, true, $multiValued);
        return new Laurus\Index(null, $schema);
    }

    private function indexWithFloatField(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addFloatField("scores", true, true, true);
        return new Laurus\Index(null, $schema);
    }

    public function testIntArrayRoundTripsThroughMultiValuedIntegerField(): void
    {
        $idx = $this->indexWithIntegerField(true);
        // Before #1178 this putDocument threw: the array arrived as a Vector,
        // which a multi-valued integer field does not accept.
        $idx->putDocument("doc1", ["title" => "t", "tags" => [1, 2, 3]]);
        $idx->commit();
        $docs = $idx->getDocuments("doc1");
        $this->assertCount(1, $docs);
        $this->assertSame([1, 2, 3], $docs[0]["tags"]);
    }

    public function testFloatArrayRoundTripsThroughMultiValuedFloatField(): void
    {
        $idx = $this->indexWithFloatField();
        $idx->putDocument("doc1", ["title" => "t", "scores" => [1.5, 2.0]]);
        $idx->commit();
        $this->assertSame([1.5, 2.0], $idx->getDocuments("doc1")[0]["scores"]);
    }

    public function testMixedIntAndFloatArrayBecomesFloatArray(): void
    {
        $idx = $this->indexWithFloatField();
        $idx->putDocument("doc1", ["title" => "t", "scores" => [1, 2.5]]);
        $idx->commit();
        $this->assertSame([1.0, 2.5], $idx->getDocuments("doc1")[0]["scores"]);
    }

    public function testEmptyArrayIsAcceptedByMultiValuedIntegerField(): void
    {
        $idx = $this->indexWithIntegerField(true);
        $idx->putDocument("doc1", ["title" => "t", "tags" => []]);
        $idx->commit();
        $this->assertSame([], $idx->getDocuments("doc1")[0]["tags"]);
    }

    public function testArrayIntoSingleValuedIntegerFieldIsStillRejected(): void
    {
        $idx = $this->indexWithIntegerField(false);
        $this->expectException(\Throwable::class);
        $idx->putDocument("doc1", ["title" => "t", "tags" => [2020, 2021]]);
    }

    // ── Multi-valued geo arrays (Issue #1174) ────────────────────────────
    //
    // A sequential array of `["lat" => .., "lon" => ..]` arrays is a
    // multi-valued geo field; each element takes the same associative-array
    // path as a single point.

    private function indexWithGeoField(bool $multiValued): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        // (name, stored, indexed, multiValued)
        $schema->addGeoField("spots", true, true, $multiValued);
        return new Laurus\Index(null, $schema);
    }

    public function testGeoArrayRoundTripsThroughMultiValuedGeoField(): void
    {
        $idx = $this->indexWithGeoField(true);
        $spots = [["lat" => 35.68, "lon" => 139.76], ["lat" => 34.69, "lon" => 135.5]];
        $idx->putDocument("doc1", ["title" => "t", "spots" => $spots]);
        $idx->commit();
        $this->assertSame($spots, $idx->getDocuments("doc1")[0]["spots"]);
    }

    public function testGeo3dArrayRoundTripsThroughMultiValuedGeo3dField(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addGeo3dField("positions", true, true, true);
        $idx = new Laurus\Index(null, $schema);
        $positions = [["x" => 1.0, "y" => 2.0, "z" => 3.0], ["x" => -4.0, "y" => 5.0, "z" => -6.0]];
        $idx->putDocument("doc1", ["title" => "t", "positions" => $positions]);
        $idx->commit();
        $this->assertSame($positions, $idx->getDocuments("doc1")[0]["positions"]);
    }

    public function testSinglePointIsWrappedOnMultiValuedGeoField(): void
    {
        $idx = $this->indexWithGeoField(true);
        $idx->putDocument("doc1", ["title" => "t", "spots" => ["lat" => 35.68, "lon" => 139.76]]);
        $idx->commit();
        $this->assertSame([["lat" => 35.68, "lon" => 139.76]], $idx->getDocuments("doc1")[0]["spots"]);
    }

    public function testEmptyArrayIsAcceptedByMultiValuedGeoField(): void
    {
        $idx = $this->indexWithGeoField(true);
        $idx->putDocument("doc1", ["title" => "t", "spots" => []]);
        $idx->commit();
        $this->assertSame([], $idx->getDocuments("doc1")[0]["spots"]);
    }

    public function testGeoArrayIntoSingleValuedGeoFieldIsRejected(): void
    {
        $idx = $this->indexWithGeoField(false);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/multi_valued/');
        $idx->putDocument("doc1", ["title" => "t", "spots" => [["lat" => 35.68, "lon" => 139.76]]]);
    }

    // ── Multi-valued datetime arrays (Issue #1184) ───────────────────────

    private function indexWithMultiValuedDatetimeField(bool $multiValued): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        // (name, stored, indexed, multiValued)
        $schema->addDatetimeField("seen_at", true, true, $multiValued);
        return new Laurus\Index(null, $schema);
    }

    public function testDatetimeArrayRoundTripsThroughMultiValuedDatetimeField(): void
    {
        $idx = $this->indexWithMultiValuedDatetimeField(true);
        $idx->putDocument("doc1", [
            "title" => "t",
            "seen_at" => ["2024-01-01T00:00:00Z", "2024-06-15T21:00:00+09:00"],
        ]);
        $idx->putDocument("doc2", ["title" => "t", "seen_at" => ["2025-03-01T00:00:00Z"]]);
        $idx->commit();
        $this->assertSame(
            ["2024-01-01T00:00:00+00:00", "2024-06-15T12:00:00+00:00"],
            $idx->getDocuments("doc1")[0]["seen_at"]
        );
        // Any instant matches a range query.
        $this->assertSame(["doc1"], $this->idsOf($idx->search("seen_at:[2024-06-01 TO 2024-12-31]")->getResults()));
    }

    public function testSingleDatetimeIsWrappedOnMultiValuedDatetimeField(): void
    {
        $idx = $this->indexWithMultiValuedDatetimeField(true);
        $idx->putDocument("doc1", ["title" => "t", "seen_at" => "2024-01-01T00:00:00Z"]);
        $idx->commit();
        $this->assertSame(["2024-01-01T00:00:00+00:00"], $idx->getDocuments("doc1")[0]["seen_at"]);
    }

    public function testEmptyArrayIsAcceptedByMultiValuedDatetimeField(): void
    {
        $idx = $this->indexWithMultiValuedDatetimeField(true);
        $idx->putDocument("doc1", ["title" => "t", "seen_at" => []]);
        $idx->commit();
        $this->assertSame([], $idx->getDocuments("doc1")[0]["seen_at"]);
    }

    public function testDatetimeArrayIntoSingleValuedDatetimeFieldIsRejected(): void
    {
        $idx = $this->indexWithMultiValuedDatetimeField(false);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/multi_valued/');
        $idx->putDocument("doc1", ["title" => "t", "seen_at" => ["2024-01-01T00:00:00Z"]]);
    }

    // Since #1175 a non-datetime string array arrives as a multi-valued text
    // value; a declared multi-valued DateTime field still rejects it, naming
    // the element that failed to parse.
    public function testNonDatetimeStringArrayIntoDatetimeFieldNamesTheBadElement(): void
    {
        $idx = $this->indexWithMultiValuedDatetimeField(true);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/tomorrow/');
        $idx->putDocument("doc1", ["title" => "t", "seen_at" => ["2024-01-01T00:00:00Z", "tomorrow"]]);
    }

    // ── Multi-valued boolean arrays (Issue #1180) ────────────────────────

    private function indexWithMultiValuedBooleanField(bool $multiValued): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        // (name, stored, indexed, multiValued)
        $schema->addBooleanField("flags", true, true, $multiValued);
        return new Laurus\Index(null, $schema);
    }

    public function testBoolArrayRoundTripsThroughMultiValuedBooleanField(): void
    {
        $idx = $this->indexWithMultiValuedBooleanField(true);
        $idx->putDocument("doc1", ["title" => "t", "flags" => [true, false]]);
        $idx->putDocument("doc2", ["title" => "t", "flags" => [false]]);
        $idx->commit();
        $this->assertSame([true, false], $idx->getDocuments("doc1")[0]["flags"]);
        // Any element matches a term query.
        $this->assertSame(["doc1"], $this->idsOf($idx->search("flags:true")->getResults()));
        $falses = $this->idsOf($idx->search("flags:false")->getResults());
        sort($falses);
        $this->assertSame(["doc1", "doc2"], $falses);
    }

    public function testSingleBoolIsWrappedOnMultiValuedBooleanField(): void
    {
        $idx = $this->indexWithMultiValuedBooleanField(true);
        $idx->putDocument("doc1", ["title" => "t", "flags" => true]);
        $idx->commit();
        $this->assertSame([true], $idx->getDocuments("doc1")[0]["flags"]);
    }

    public function testEmptyArrayIsAcceptedByMultiValuedBooleanField(): void
    {
        $idx = $this->indexWithMultiValuedBooleanField(true);
        $idx->putDocument("doc1", ["title" => "t", "flags" => []]);
        $idx->commit();
        $this->assertSame([], $idx->getDocuments("doc1")[0]["flags"]);
    }

    public function testBoolArrayIntoSingleValuedBooleanFieldIsRejected(): void
    {
        $idx = $this->indexWithMultiValuedBooleanField(false);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/multi_valued/');
        $idx->putDocument("doc1", ["title" => "t", "flags" => [true]]);
    }

    public function testMixedBoolAndIntArrayIsRejected(): void
    {
        $idx = $this->indexWithMultiValuedBooleanField(true);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/numeric/');
        $idx->putDocument("doc1", ["title" => "t", "flags" => [true, 1]]);
    }

    // ── Multi-valued text arrays (Issue #1175) ───────────────────────────

    private function indexWithMultiValuedTextField(bool $multiValued, ?int $gap = null): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        // (name, stored, indexed, termVectors, docValues, analyzer, multiValued, positionIncrementGap)
        if ($gap === null) {
            $schema->addTextField("notes", true, true, true, true, null, $multiValued);
        } else {
            $schema->addTextField("notes", true, true, true, true, null, $multiValued, $gap);
        }
        return new Laurus\Index(null, $schema);
    }

    public function testStringArrayRoundTripsThroughMultiValuedTextField(): void
    {
        $idx = $this->indexWithMultiValuedTextField(true);
        $idx->putDocument("doc1", ["title" => "t", "notes" => ["hello world", "foo bar"]]);
        $idx->putDocument("doc2", ["title" => "t", "notes" => ["foo bar"]]);
        $idx->commit();
        $this->assertSame(["hello world", "foo bar"], $idx->getDocuments("doc1")[0]["notes"]);
        // Any element matches a term query.
        $this->assertSame(["doc1"], $this->idsOf($idx->search("notes:hello")->getResults()));
        $bar = $this->idsOf($idx->search("notes:bar")->getResults());
        sort($bar);
        $this->assertSame(["doc1", "doc2"], $bar);
    }

    public function testSingleStringIsWrappedOnMultiValuedTextField(): void
    {
        $idx = $this->indexWithMultiValuedTextField(true);
        $idx->putDocument("doc1", ["title" => "t", "notes" => "hello world"]);
        $idx->commit();
        $this->assertSame(["hello world"], $idx->getDocuments("doc1")[0]["notes"]);
    }

    public function testEmptyArrayIsAcceptedByMultiValuedTextField(): void
    {
        $idx = $this->indexWithMultiValuedTextField(true);
        $idx->putDocument("doc1", ["title" => "t", "notes" => []]);
        $idx->commit();
        $this->assertSame([], $idx->getDocuments("doc1")[0]["notes"]);
    }

    public function testStringArrayIntoSingleValuedTextFieldIsRejected(): void
    {
        $idx = $this->indexWithMultiValuedTextField(false);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/multi_valued/');
        $idx->putDocument("doc1", ["title" => "t", "notes" => ["a", "b"]]);
    }

    // The datetime path keeps precedence: an all-ISO 8601 string array is a
    // datetime array, so a datetime field's output round-trips.
    public function testRfc3339StringArrayStillBecomesDatetimeArray(): void
    {
        $idx = $this->indexWithMultiValuedDatetimeField(true);
        $idx->putDocument("doc1", ["title" => "t", "seen_at" => ["2024-01-01T00:00:00Z"]]);
        $idx->commit();
        $this->assertSame(["2024-01-01T00:00:00+00:00"], $idx->getDocuments("doc1")[0]["seen_at"]);
    }

    // With the default gap a phrase cannot span two elements; with a gap of
    // 0 the elements are numbered as if concatenated and it can.
    public function testPositionIncrementGapKeepsPhrasesInsideOneElement(): void
    {
        $idx = $this->indexWithMultiValuedTextField(true);
        $idx->putDocument("doc1", ["title" => "t", "notes" => ["hello world", "foo bar"]]);
        $idx->commit();
        $this->assertSame(["doc1"], $this->idsOf($idx->search('notes:"hello world"')->getResults()));
        $this->assertSame([], $this->idsOf($idx->search('notes:"world foo"')->getResults()));

        $contiguous = $this->indexWithMultiValuedTextField(true, 0);
        $contiguous->putDocument("doc1", ["title" => "t", "notes" => ["hello world", "foo bar"]]);
        $contiguous->commit();
        $this->assertSame(["doc1"], $this->idsOf($contiguous->search('notes:"world foo"')->getResults()));
    }

    // ── Multi-valued bytes arrays (Issue #1176) ──────────────────────────

    private function indexWithMultiValuedBytesField(bool $multiValued): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        // (name, stored, multiValued)
        $schema->addBytesField("blobs", true, $multiValued);
        return new Laurus\Index(null, $schema);
    }

    // A declared `Bytes` field treats a plain PHP string as base64, so the
    // array elements sent in must be base64-encoded; they read back as the
    // raw decoded bytes, the same asymmetry the scalar `Bytes` field follows.
    public function testBytesArrayRoundTripsThroughMultiValuedBytesField(): void
    {
        $idx = $this->indexWithMultiValuedBytesField(true);
        $idx->putDocument("doc1", [
            "title" => "t",
            "blobs" => [base64_encode("hello"), base64_encode("world")],
        ]);
        $idx->commit();
        $this->assertSame(["hello", "world"], $idx->getDocuments("doc1")[0]["blobs"]);
    }

    public function testSingleBytesValueIsWrappedOnMultiValuedBytesField(): void
    {
        $idx = $this->indexWithMultiValuedBytesField(true);
        $idx->putDocument("doc1", ["title" => "t", "blobs" => base64_encode("hello")]);
        $idx->commit();
        $this->assertSame(["hello"], $idx->getDocuments("doc1")[0]["blobs"]);
    }

    public function testEmptyArrayIsAcceptedByMultiValuedBytesField(): void
    {
        $idx = $this->indexWithMultiValuedBytesField(true);
        $idx->putDocument("doc1", ["title" => "t", "blobs" => []]);
        $idx->commit();
        $this->assertSame([], $idx->getDocuments("doc1")[0]["blobs"]);
    }

    public function testBytesArrayIntoSingleValuedBytesFieldIsRejected(): void
    {
        $idx = $this->indexWithMultiValuedBytesField(false);
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/multi_valued/');
        $idx->putDocument("doc1", ["title" => "t", "blobs" => [base64_encode("hello")]]);
    }

    public function testMixedGeoDimensionArrayIsRejected(): void
    {
        $idx = $this->indexWithGeoField(true);
        $this->expectException(\Throwable::class);
        $idx->putDocument("doc1", [
            "title" => "t",
            "spots" => [["lat" => 35.68, "lon" => 139.76], ["x" => 1.0, "y" => 2.0, "z" => 3.0]],
        ]);
    }

    // ── DateTimeRangeQuery (Issue #1179) ────────────────────────────────

    private function indexWithDateField(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addDatetimeField("created_at");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("d1", ["title" => "jan", "created_at" => "2024-01-01T00:00:00Z"]);
        $idx->putDocument("d2", ["title" => "jun", "created_at" => "2024-06-15T12:00:00Z"]);
        $idx->putDocument("d3", ["title" => "next", "created_at" => "2025-01-01T00:00:00Z"]);
        $idx->commit();
        return $idx;
    }

    private function idsOf(array $results): array
    {
        $ids = array_map(fn ($r) => $r->getId(), $results);
        sort($ids);
        return $ids;
    }

    public function testDateTimeRangeQueryWithDateOnlyBounds(): void
    {
        $idx = $this->indexWithDateField();
        $q = new Laurus\DateTimeRangeQuery("created_at", "2024-01-01", "2024-12-31");
        $this->assertSame(["d1", "d2"], $this->idsOf($idx->search($q)->getResults()));
        $this->assertStringContainsString("DateTimeRangeQuery", (string) $q);
    }

    public function testDateTimeRangeQueryWithRfc3339AndOpenBound(): void
    {
        $idx = $this->indexWithDateField();
        // +09:00 is normalized to UTC: 2024-06-15T21:00:00+09:00 == 12:00Z.
        $q = new Laurus\DateTimeRangeQuery("created_at", "2024-06-15T21:00:00+09:00", null);
        $this->assertSame(["d2", "d3"], $this->idsOf($idx->search($q)->getResults()));
        $q = new Laurus\DateTimeRangeQuery("created_at", null, "2024-06-15T12:00:00");
        $this->assertSame(["d1", "d2"], $this->idsOf($idx->search($q)->getResults()));
    }

    /**
     * A bound left out is open, as `null` is: the API reference writes both
     * bounds `= null`, and they used to be required (Issue #1613).
     */
    public function testDateTimeRangeQueryBoundsCanBeLeftOut(): void
    {
        $idx = $this->indexWithDateField();
        $search = fn (Laurus\DateTimeRangeQuery $q) => $this->idsOf($idx->search($q)->getResults());
        $this->assertSame(
            $search(new Laurus\DateTimeRangeQuery("created_at", null, null)),
            $search(new Laurus\DateTimeRangeQuery("created_at"))
        );
        $this->assertSame(["d1", "d2", "d3"], $search(new Laurus\DateTimeRangeQuery("created_at")));
        $this->assertSame(
            ["d2", "d3"],
            $search(new Laurus\DateTimeRangeQuery("created_at", "2024-06-15T12:00:00Z"))
        );
        $this->assertSame(
            ["d1", "d2"],
            $search(new Laurus\DateTimeRangeQuery("created_at", max: "2024-06-15T12:00:00Z"))
        );
    }

    public function testDateTimeRangeQueryDslFormReachesTheIndex(): void
    {
        $idx = $this->indexWithDateField();
        $results = $idx->search("created_at:{2024-01-01 TO 2024-12-31}")->getResults();
        $this->assertSame(["d2"], $this->idsOf($results));
    }

    public function testDateTimeRangeQueryRejectsMalformedBound(): void
    {
        $idx = $this->indexWithDateField();
        $q = new Laurus\DateTimeRangeQuery("created_at", "yesterday", null);
        $this->expectException(\Throwable::class);
        $idx->search($q);
    }

    public function testNumericRangeQuery(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addIntegerField("year");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("d1", ["title" => "old", "year" => 2000]);
        $idx->putDocument("d2", ["title" => "new", "year" => 2024]);
        $idx->commit();
        $q = new Laurus\NumericRangeQuery("year", 2020, 2030);
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
        $this->assertEquals("d2", $results[0]->getId());
    }

    private function priceIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addFloatField("price");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("neg", ["price" => -1.5]);
        $idx->putDocument("small", ["price" => 3.0]);
        $idx->putDocument("big", ["price" => 10.0]);
        $idx->commit();
        return $idx;
    }

    private static function ids(array $results): array
    {
        $ids = array_map(fn ($r) => $r->getId(), $results);
        sort($ids);
        return $ids;
    }

    /**
     * Issue #1601: a NAN bound used to match nothing without an error in a
     * float range, and to become an open side in an integer range (the
     * default), where `i64::from_zval` returned `None` for a float.
     */
    public function testNumericRangeQueryRejectsANanBound(): void
    {
        $idx = $this->priceIndex();
        $wrong = [];
        foreach ([[NAN, 5.0, "integer"], [NAN, 5.0, "float"], [0.0, NAN, "float"]] as [$min, $max, $type]) {
            try {
                $idx->search(new Laurus\NumericRangeQuery("price", $min, $max, $type));
                $wrong[] = "$type [$min, $max]: no error";
            } catch (\ValueError $e) {
                if (!str_contains($e->getMessage(), "has a NaN bound")) {
                    $wrong[] = "$type [$min, $max]: " . $e->getMessage();
                }
            }
        }
        $this->assertSame([], $wrong);
    }

    /**
     * Issue #1601: a bound of the other numeric type is read as a number
     * instead of becoming an open side, and an infinite bound compares as a
     * number, like an open side.
     */
    public function testNumericRangeQueryReadsEitherNumericType(): void
    {
        $idx = $this->priceIndex();
        // An int in a float range: the bound 5, not an open side.
        $this->assertSame(
            ["neg", "small"],
            self::ids($idx->search(new Laurus\NumericRangeQuery("price", null, 5, "float"))->getResults())
        );
        // A float in an integer range is truncated: [-1.9, 4.9] is [-1, 4].
        $this->assertSame(
            ["small"],
            self::ids($idx->search(new Laurus\NumericRangeQuery("price", -1.9, 4.9))->getResults())
        );
        $this->assertSame(
            ["big", "small"],
            self::ids($idx->search(new Laurus\NumericRangeQuery("price", 0.0, INF, "float"))->getResults())
        );
    }

    /**
     * Issue #1605: a bound that is neither null, an int nor a float used to
     * become an open side without an error; it now throws a TypeError naming
     * the bound, in an integer and in a float range.
     */
    public function testNumericRangeQueryRejectsABoundItCannotRead(): void
    {
        $wrong = [];
        foreach (
            [
                ["5", 10, "integer", "min"],
                [0, "10", "float", "max"],
                [[1], 10, "integer", "min"],
                [0, true, "float", "max"],
                [false, 10, "integer", "min"],
            ] as [$min, $max, $type, $bound]
        ) {
            try {
                new Laurus\NumericRangeQuery("price", $min, $max, $type);
                $wrong[] = "$type $bound: no error";
            } catch (\TypeError $e) {
                if (!str_contains($e->getMessage(), "NumericRangeQuery: $bound must be")) {
                    $wrong[] = "$type $bound: " . $e->getMessage();
                }
            }
        }
        $this->assertSame([], $wrong);
    }

    // ── SpanQuery ───────────────────────────────────────────────────────

    public function testSpanQueryNear(): void
    {
        // Plain term-only `near` already works via `SpanQuery::near`.
        $schema = new Laurus\Schema();
        $schema->addTextField("body", true, true, true);
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("d1", ["body" => "the quick brown fox"]);
        $idx->putDocument("d2", ["body" => "the slow red fox"]);
        $idx->commit();
        $q = Laurus\SpanQuery::near("body", ["quick", "fox"], 2, true);
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
        $this->assertEquals("d1", $results[0]->getId());
    }

    public function testSpanQueryNearSpansWithNestedClauses(): void
    {
        // `nearSpans` accepts pre-built SpanQuery instances, so callers can
        // nest other span constructions (e.g. another `near`, `containing`,
        // `within`) inside a `SpanNear`. The simplest exercise wraps two
        // bare `term` clauses and verifies the result is identical to the
        // plain `near` form.
        $schema = new Laurus\Schema();
        $schema->addTextField("body", true, true, true);
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("d1", ["body" => "the quick brown fox"]);
        $idx->putDocument("d2", ["body" => "the slow red fox"]);
        $idx->commit();
        $clauses = [
            Laurus\SpanQuery::term("body", "quick"),
            Laurus\SpanQuery::term("body", "fox"),
        ];
        $q = Laurus\SpanQuery::nearSpans("body", $clauses, 2, true);
        $results = $idx->search($q)->getResults();
        $this->assertCount(1, $results);
        $this->assertEquals("d1", $results[0]->getId());
    }

    // ── Geo3d (3D ECEF) ─────────────────────────────────────────────────

    public function testGeo3dFieldRoundTrip(): void
    {
        $idx = $this->createGeo3dIndex();
        $docs = $idx->getDocuments("tokyo_tower");
        $this->assertCount(1, $docs);
        $this->assertEquals("Tokyo Tower", $docs[0]["name"]);
        $this->assertEqualsWithDelta(-3955182.0, $docs[0]["position"]["x"], 1.0);
        $this->assertEqualsWithDelta(3350553.0, $docs[0]["position"]["y"], 1.0);
        $this->assertEqualsWithDelta(3700276.0, $docs[0]["position"]["z"], 1.0);
    }

    public function testGeo3dDistanceQuerySmallRadius(): void
    {
        // 50 km sphere around Tokyo Tower returns Tower + Skytree only.
        $idx = $this->createGeo3dIndex();
        $q = Laurus\Geo3dDistanceQuery::withinSphere(
            "position", -3955182.0, 3350553.0, 3700276.0, 50000.0
        );
        $results = $idx->search($q, 10)->getResults();
        $ids = array_map(fn($r) => $r->getId(), $results);
        sort($ids);
        $this->assertEquals(["tokyo_skytree", "tokyo_tower"], $ids);
    }

    public function testGeo3dBoundingBoxQuery(): void
    {
        // Central-Tokyo box returns Tower + Skytree only (Mt. Fuji and Sydney
        // are outside the small AABB).
        $idx = $this->createGeo3dIndex();
        $q = Laurus\Geo3dBoundingBoxQuery::withinBox(
            "position",
            -3962000.0, 3340000.0, 3690000.0,
            -3954000.0, 3360000.0, 3710000.0
        );
        $results = $idx->search($q, 10)->getResults();
        $ids = array_map(fn($r) => $r->getId(), $results);
        sort($ids);
        $this->assertEquals(["tokyo_skytree", "tokyo_tower"], $ids);
    }

    public function testGeo3dNearestQuery(): void
    {
        // k = 3 around Mt. Fuji returns Fuji + Tower + Skytree.
        $idx = $this->createGeo3dIndex();
        $q = Laurus\Geo3dNearestQuery::kNearest(
            "position", -3916073.0, 3437037.0, 3672751.0, 3
        );
        $results = $idx->search($q, 3)->getResults();
        $this->assertCount(3, $results);
        $this->assertEquals("mt_fuji", $results[0]->getId());
        $ids = array_map(fn($r) => $r->getId(), $results);
        sort($ids);
        $this->assertEquals(["mt_fuji", "tokyo_skytree", "tokyo_tower"], $ids);
    }

    public function testGeo3dNearestQueryWithMaxRadius(): void
    {
        // `maxRadiusM` leaves out what is farther, even with fewer than `k`
        // (Issue #2142).
        $idx = $this->createGeo3dIndex();
        $ids = function (float $maxRadiusM) use ($idx): array {
            $q = Laurus\Geo3dNearestQuery::kNearest(
                "position", -3955182.0, 3350553.0, 3700276.0, 3, $maxRadiusM
            );
            $ids = array_map(fn($r) => $r->getId(), $idx->search($q, 3)->getResults());
            sort($ids);
            return $ids;
        };
        $this->assertEquals(["tokyo_skytree", "tokyo_tower"], $ids(50000.0));
        $this->assertEquals(["mt_fuji", "tokyo_skytree", "tokyo_tower"], $ids(10000000.0));
    }

    // ── Nearest points of a Geo field (Issue #2142) ──────────────────────
    //
    // The two places nearest to (10, 30) are bars, so that the nearest cafes
    // are found only among the cafes. "mirror" is at the center with its
    // latitude and longitude swapped. How far each place is from the center
    // is in the comment, in meters.

    private const GEO_NEAREST_PLACES = [
        "bar_near" => ["bar", 10.001, 30.0], // 111
        "bar_next" => ["bar", 10.0, 30.002], // 219
        "cafe_closed" => ["cafe closed", 10.003, 30.0], // 334
        "cafe_near" => ["cafe", 10.0, 30.004], // 438
        "cafe_next" => ["cafe", 10.005, 30.0], // 556
        "cafe_far" => ["cafe", 10.1, 30.0], // 11,119
        "mirror" => ["cafe", 30.0, 10.0],
    ];

    private function createGeoNearestIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("kind");
        $schema->addGeoField("location");
        $idx = new Laurus\Index(null, $schema);
        foreach (self::GEO_NEAREST_PLACES as $id => [$kind, $lat, $lon]) {
            $idx->putDocument($id, ["kind" => $kind, "location" => ["lat" => $lat, "lon" => $lon]]);
        }
        $idx->commit();
        return $idx;
    }

    private function geoNearest(int $k, ?float $maxRadiusM = null): Laurus\GeoNearestQuery
    {
        return Laurus\GeoNearestQuery::kNearest("location", 10.0, 30.0, $k, $maxRadiusM);
    }

    /** @return string[] the ids of the hits, the best first */
    private function geoNearestHits(Laurus\Index $idx, object|string $query): array
    {
        return array_map(fn ($r) => $r->getId(), $idx->search($query, 20)->getResults());
    }

    public function testGeoNearestQueryRanksTheNearestFirst(): void
    {
        $idx = $this->createGeoNearestIndex();
        $results = $idx->search($this->geoNearest(3), 20)->getResults();
        $this->assertSame(
            ["bar_near", "bar_next", "cafe_closed"],
            array_map(fn ($r) => $r->getId(), $results)
        );
        foreach ([0 => 0.001, 2 => 0.003] as $rank => $degrees) {
            $km = 6371.0 * deg2rad($degrees);
            $this->assertEqualsWithDelta(1 / (1 + $km), $results[$rank]->getScore(), 1e-6);
        }
    }

    public function testGeoNearestQueryGivesTheHitsOfTheDsl(): void
    {
        $idx = $this->createGeoNearestIndex();
        $dsl = $this->geoNearestHits($idx, "location:geo_nearest(10, 30, 4)");
        $this->assertSame(["bar_near", "bar_next", "cafe_closed", "cafe_near"], $dsl);
        $this->assertSame($dsl, $this->geoNearestHits($idx, $this->geoNearest(4)));
    }

    public function testGeoNearestQueryInABooleanQuery(): void
    {
        $idx = $this->createGeoNearestIndex();
        $cafe = new Laurus\TermQuery("kind", "cafe");

        // `must` and `mustNot` narrow the documents it picks from.
        $must = new Laurus\BooleanQuery();
        $must->must($cafe);
        $must->mustNot(new Laurus\TermQuery("kind", "closed"));
        $must->must($this->geoNearest(2));
        $this->assertSame(["cafe_near", "cafe_next"], $this->geoNearestHits($idx, $must));

        // `should` does not.
        $should = new Laurus\BooleanQuery();
        $should->should($cafe);
        $should->must($this->geoNearest(2));
        $this->assertSame(["bar_near", "bar_next"], $this->geoNearestHits($idx, $should));

        $mustNot = new Laurus\BooleanQuery();
        $mustNot->must($cafe);
        $mustNot->mustNot($this->geoNearest(1));
        $this->assertSame(
            ["cafe_far", "cafe_near", "cafe_next", "mirror"],
            $this->idsOf($idx->search($mustNot, 20)->getResults())
        );
    }

    public function testGeoNearestQueryAndTheFilterOfARequest(): void
    {
        $idx = $this->createGeoNearestIndex();
        $cafe = new Laurus\TermQuery("kind", "cafe");
        $hits = function (object $lexical, object $filter) use ($idx): array {
            $req = new Laurus\SearchRequest(
                null, // query
                $lexical, // lexicalQuery
                null, // vectorQuery
                $filter, // filterQuery
                null, // fusion
                20, // limit
            );
            return array_map(fn ($r) => $r->getId(), $idx->search($req)->getResults());
        };
        $this->assertSame(["cafe_closed", "cafe_near"], $hits($this->geoNearest(2), $cafe));
        // As the filter it picks its 3 documents on its own: 2 bars and a cafe.
        $this->assertSame(["cafe_closed"], $hits($cafe, $this->geoNearest(3)));
    }

    public function testGeoNearestQueryWithMaxRadius(): void
    {
        $idx = $this->createGeoNearestIndex();
        $all = array_keys(self::GEO_NEAREST_PLACES);
        $this->assertSame(["bar_near", "bar_next"], $this->geoNearestHits($idx, $this->geoNearest(10, 300.0)));
        $this->assertSame($all, $this->geoNearestHits($idx, $this->geoNearest(10, null)));
        $this->assertSame(
            $all,
            $this->geoNearestHits($idx, Laurus\GeoNearestQuery::kNearest("location", 10.0, 30.0, 10))
        );
    }

    public function testGeoNearestQueryRejectsAnInvalidCenterWhenBuilt(): void
    {
        foreach ([
            [95.0, 0.0, "latitude: 95"],
            [0.0, -181.0, "longitude: -181"],
            [NAN, 0.0, "latitude: NaN"],
        ] as [$lat, $lon, $message]) {
            $thrown = null;
            try {
                Laurus\GeoNearestQuery::kNearest("location", $lat, $lon, 10);
            } catch (\Throwable $e) {
                $thrown = $e;
            }
            $this->assertInstanceOf(\ValueError::class, $thrown, $message);
            $this->assertStringContainsString($message, $thrown->getMessage());
        }
    }

    public function testGeoNearestQueryToString(): void
    {
        $this->assertSame(
            "GeoNearestQuery.kNearest(field='location', lat=10, lon=30, k=5)",
            (string) $this->geoNearest(5)
        );
    }

    // ── Polygons and polylines (Issue #1596) ─────────────────────────────
    //
    // The points are placed so that reading a vertex with its latitude and
    // longitude swapped gives another valid shape with other hits: "mirror"
    // is "inside" with its coordinates swapped.

    private const GEO_SHAPE_POINTS = [
        // Around the polygon: latitudes 10 to 20, longitudes 30 to 40, with
        // a hole over latitudes 14 to 16, longitudes 34 to 36.
        "inside" => ["lat" => 12.0, "lon" => 32.0],
        "inside_east" => ["lat" => 18.0, "lon" => 38.0],
        "in_hole" => ["lat" => 15.0, "lon" => 35.0],
        "outside" => ["lat" => 25.0, "lon" => 35.0],
        "mirror" => ["lat" => 32.0, "lon" => 12.0],
        // Around the polyline along the equator from longitude 0 to 10.
        "on_line" => ["lat" => 0.0, "lon" => 3.0],
        "near_line" => ["lat" => 1.0, "lon" => 5.0],
        "past_end" => ["lat" => 0.0, "lon" => 11.5],
        "far" => ["lat" => 5.0, "lon" => 5.0],
    ];

    private const GEO_SHAPE_POSITIONS = [
        // Around the 3D polyline (0, 0, 0) -> (1000, 0, 0) -> (1000, 1000, 0).
        "p_on" => ["x" => 500.0, "y" => 0.0, "z" => 0.0],
        "p_near" => ["x" => 1000.0, "y" => 500.0, "z" => 50.0],
        "p_end" => ["x" => 1000.0, "y" => 1060.0, "z" => 0.0],
        "p_far" => ["x" => 500.0, "y" => 500.0, "z" => 0.0],
    ];

    // Around the 3D polygons (Issue #1844), on a sphere: latitude,
    // longitude and height in meters. The first polygon is
    // GEO_SHAPE_EXTERIOR with GEO_SHAPE_HOLE, the second spans the
    // antimeridian, from longitude 170 to -170 and latitude -10 to 10.
    private const GEO_SHAPE_SURFACE = [
        "s_inside" => [12.0, 32.0, 0.0],
        "s_inside_east" => [18.0, 38.0, 0.0],
        "s_raised" => [12.0, 38.0, 100000.0],
        "s_in_hole" => [15.0, 35.0, 0.0],
        "s_outside" => [25.0, 35.0, 0.0],
        "s_date_west" => [0.0, 175.0, 0.0],
        "s_date_east" => [5.0, -175.0, 0.0],
        "s_date_far" => [0.0, 160.0, 0.0],
    ];

    private const GEO_SHAPE_POLYGON_3D_HITS = ["s_inside", "s_inside_east", "s_raised"];

    private const GEO_SHAPE_DATE_LINE_HITS = ["s_date_east", "s_date_west"];

    private const GEO_SHAPE_EXTERIOR = [
        ["lat" => 10.0, "lon" => 30.0],
        ["lat" => 10.0, "lon" => 40.0],
        ["lat" => 20.0, "lon" => 40.0],
        ["lat" => 20.0, "lon" => 30.0],
    ];

    private const GEO_SHAPE_HOLE = [
        ["lat" => 14.0, "lon" => 34.0],
        ["lat" => 14.0, "lon" => 36.0],
        ["lat" => 16.0, "lon" => 36.0],
        ["lat" => 16.0, "lon" => 34.0],
    ];

    private const GEO_SHAPE_LINE = [["lat" => 0.0, "lon" => 0.0], ["lat" => 0.0, "lon" => 10.0]];

    private const GEO_SHAPE_LINE_3D = [
        ["x" => 0.0, "y" => 0.0, "z" => 0.0],
        ["x" => 1000.0, "y" => 0.0, "z" => 0.0],
        ["x" => 1000.0, "y" => 1000.0, "z" => 0.0],
    ];

    /** The point at a latitude, longitude and height on a sphere. */
    private static function ecef(float $lat, float $lon, float $height = 0.0): array
    {
        $r = 6371000.0 + $height;
        $lat = deg2rad($lat);
        $lon = deg2rad($lon);
        return ["x" => $r * cos($lat) * cos($lon), "y" => $r * cos($lat) * sin($lon), "z" => $r * sin($lat)];
    }

    /** The ring of `lat`/`lon` vertices on a sphere. */
    private static function ring(array $vertices): array
    {
        return array_map(fn ($v) => self::ecef($v["lat"], $v["lon"]), $vertices);
    }

    /** The rings of a `geo3d_polygon` in the DSL. */
    private static function dslRings(array ...$rings): string
    {
        return implode(", ", array_map(
            fn ($ring) => "(" . implode(", ", array_merge(...array_map(
                fn ($v) => [sprintf("%.6f", $v["x"]), sprintf("%.6f", $v["y"]), sprintf("%.6f", $v["z"])],
                $ring
            ))) . ")",
            $rings
        ));
    }

    private static function dateLine(): array
    {
        return self::ring([
            ["lat" => -10.0, "lon" => 170.0],
            ["lat" => -10.0, "lon" => -170.0],
            ["lat" => 10.0, "lon" => -170.0],
            ["lat" => 10.0, "lon" => 170.0],
        ]);
    }

    private function createGeoShapesIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("kind");
        $schema->addGeoField("location");
        $schema->addGeo3dField("position");
        $idx = new Laurus\Index(null, $schema);
        foreach (self::GEO_SHAPE_POINTS as $id => $point) {
            $kind = $id === "inside_east" ? "bar" : "cafe";
            $idx->putDocument($id, ["kind" => $kind, "location" => $point]);
        }
        foreach (self::GEO_SHAPE_POSITIONS as $id => $position) {
            $idx->putDocument($id, ["kind" => "cafe", "position" => $position]);
        }
        foreach (self::GEO_SHAPE_SURFACE as $id => [$lat, $lon, $height]) {
            $kind = $id === "s_inside_east" ? "bar" : "cafe";
            $idx->putDocument($id, ["kind" => $kind, "position" => self::ecef($lat, $lon, $height)]);
        }
        $idx->commit();
        return $idx;
    }

    private function geoPolygon(): Laurus\GeoPolygonQuery
    {
        return Laurus\GeoPolygonQuery::withinPolygon(
            "location", self::GEO_SHAPE_EXTERIOR, [self::GEO_SHAPE_HOLE]
        );
    }

    private function geoPolyline(): Laurus\GeoPolylineQuery
    {
        return Laurus\GeoPolylineQuery::withinDistance("location", self::GEO_SHAPE_LINE, 200000.0);
    }

    private function geo3dPolyline(): Laurus\Geo3dPolylineQuery
    {
        return Laurus\Geo3dPolylineQuery::withinDistance("position", self::GEO_SHAPE_LINE_3D, 100.0);
    }

    private function geo3dPolygon(): Laurus\Geo3dPolygonQuery
    {
        return Laurus\Geo3dPolygonQuery::withinPolygon(
            "position", self::ring(self::GEO_SHAPE_EXTERIOR), [self::ring(self::GEO_SHAPE_HOLE)]
        );
    }

    private function geo3dDateLine(): Laurus\Geo3dPolygonQuery
    {
        return Laurus\Geo3dPolygonQuery::withinPolygon("position", self::dateLine());
    }

    /** @return array<int, array{0: object, 1: string[]}> each query with its hits, sorted */
    private function geoShapeQueries(): array
    {
        return [
            [$this->geoPolygon(), ["inside", "inside_east"]],
            [$this->geoPolyline(), ["near_line", "on_line", "past_end"]],
            [$this->geo3dPolyline(), ["p_end", "p_near", "p_on"]],
            [$this->geo3dPolygon(), self::GEO_SHAPE_POLYGON_3D_HITS],
            [$this->geo3dDateLine(), self::GEO_SHAPE_DATE_LINE_HITS],
        ];
    }

    /** @return string[] the ids of the cafes, sorted */
    private function geoShapeCafes(): array
    {
        $ids = array_merge(
            array_keys(self::GEO_SHAPE_POINTS),
            array_keys(self::GEO_SHAPE_POSITIONS),
            array_keys(self::GEO_SHAPE_SURFACE)
        );
        $ids = array_values(array_filter($ids, fn ($id) => !in_array($id, ["inside_east", "s_inside_east"], true)));
        sort($ids);
        return $ids;
    }

    public function testGeoPolygonQueryWithAHole(): void
    {
        $idx = $this->createGeoShapesIndex();
        $this->assertSame(
            ["inside", "inside_east"],
            $this->idsOf($idx->search($this->geoPolygon(), 20)->getResults())
        );
    }

    public function testGeoPolygonQueryWithoutHolesTakesTheHole(): void
    {
        $idx = $this->createGeoShapesIndex();
        $q = Laurus\GeoPolygonQuery::withinPolygon("location", self::GEO_SHAPE_EXTERIOR);
        $this->assertSame(
            ["in_hole", "inside", "inside_east"],
            $this->idsOf($idx->search($q, 20)->getResults())
        );
    }

    public function testGeoPolylineQueryRanksTheClosestFirst(): void
    {
        // 0 m, about 111 km and about 167 km of 200 km.
        $idx = $this->createGeoShapesIndex();
        $results = $idx->search($this->geoPolyline(), 20)->getResults();
        $this->assertSame(
            ["on_line", "near_line", "past_end"],
            array_map(fn ($r) => $r->getId(), $results)
        );
        $this->assertEqualsWithDelta(1.0, $results[0]->getScore(), 1e-6);
    }

    public function testGeo3dPolylineQueryRanksTheClosestFirst(): void
    {
        // 0 m, 50 m and 60 m of 100 m.
        $idx = $this->createGeoShapesIndex();
        $results = $idx->search($this->geo3dPolyline(), 20)->getResults();
        $this->assertSame(["p_on", "p_near", "p_end"], array_map(fn ($r) => $r->getId(), $results));
        foreach ([1.0, 0.5, 0.4] as $i => $score) {
            $this->assertEqualsWithDelta($score, $results[$i]->getScore(), 1e-6);
        }
    }

    public function testGeo3dPolygonQueryWithAHole(): void
    {
        // Whatever the height: s_raised is 100 km above the surface.
        $idx = $this->createGeoShapesIndex();
        $results = $idx->search($this->geo3dPolygon(), 20)->getResults();
        $this->assertSame(self::GEO_SHAPE_POLYGON_3D_HITS, $this->idsOf($results));
        foreach ($results as $result) {
            $this->assertEqualsWithDelta(1.0, $result->getScore(), 1e-6);
        }
    }

    public function testGeo3dPolygonQueryWithoutHolesTakesTheHole(): void
    {
        $idx = $this->createGeoShapesIndex();
        $exterior = self::ring(self::GEO_SHAPE_EXTERIOR);
        foreach ([
            Laurus\Geo3dPolygonQuery::withinPolygon("position", $exterior),
            Laurus\Geo3dPolygonQuery::withinPolygon("position", $exterior, null),
            Laurus\Geo3dPolygonQuery::withinPolygon("position", $exterior, []),
        ] as $q) {
            $this->assertSame(
                ["s_in_hole", "s_inside", "s_inside_east", "s_raised"],
                $this->idsOf($idx->search($q, 20)->getResults()),
                (string) $q
            );
        }
    }

    public function testGeo3dPolygonQueryAcrossTheAntimeridian(): void
    {
        $idx = $this->createGeoShapesIndex();
        $this->assertSame(
            self::GEO_SHAPE_DATE_LINE_HITS,
            $this->idsOf($idx->search($this->geo3dDateLine(), 20)->getResults())
        );
    }

    public function testGeoShapeDslGivesTheSameHits(): void
    {
        $idx = $this->createGeoShapesIndex();
        $ranked = fn ($q) => array_map(fn ($r) => $r->getId(), $idx->search($q, 20)->getResults());
        $this->assertSame(
            $this->idsOf($idx->search($this->geoPolygon(), 20)->getResults()),
            $this->idsOf($idx->search(
                "location:geo_polygon((10, 30, 10, 40, 20, 40, 20, 30), (14, 34, 14, 36, 16, 36, 16, 34))",
                20
            )->getResults())
        );
        $this->assertSame(
            $ranked($this->geoPolyline()),
            $ranked("location:geo_polyline((0, 0, 0, 10), 200000)")
        );
        $this->assertSame(
            $ranked($this->geo3dPolyline()),
            $ranked("position:geo3d_polyline((0, 0, 0, 1000, 0, 0, 1000, 1000, 0), 100)")
        );
        $ids = fn ($q) => $this->idsOf($idx->search($q, 20)->getResults());
        $this->assertSame(self::GEO_SHAPE_POLYGON_3D_HITS, $ids($this->geo3dPolygon()));
        $this->assertSame(
            $ids($this->geo3dPolygon()),
            $ids("position:geo3d_polygon(" . self::dslRings(
                self::ring(self::GEO_SHAPE_EXTERIOR),
                self::ring(self::GEO_SHAPE_HOLE)
            ) . ")")
        );
        $this->assertSame(
            $ids($this->geo3dDateLine()),
            $ids("position:geo3d_polygon(" . self::dslRings(self::dateLine()) . ")")
        );
    }

    public function testGeoShapeQueriesInABooleanQuery(): void
    {
        $idx = $this->createGeoShapesIndex();
        $cafes = $this->geoShapeCafes();
        foreach ($this->geoShapeQueries() as [$query, $hits]) {
            $must = new Laurus\BooleanQuery();
            $must->must($query);
            $must->must(new Laurus\TermQuery("kind", "cafe"));
            $this->assertSame(
                array_values(array_intersect($hits, $cafes)),
                $this->idsOf($idx->search($must, 20)->getResults()),
                (string) $query
            );

            $mustNot = new Laurus\BooleanQuery();
            $mustNot->must(new Laurus\TermQuery("kind", "cafe"));
            $mustNot->mustNot($query);
            $this->assertSame(
                array_values(array_diff($cafes, $hits)),
                $this->idsOf($idx->search($mustNot, 20)->getResults()),
                (string) $query
            );
        }
    }

    public function testGeoShapeQueriesAsAFilter(): void
    {
        $idx = $this->createGeoShapesIndex();
        $cafes = $this->geoShapeCafes();
        foreach ($this->geoShapeQueries() as [$query, $hits]) {
            $req = new Laurus\SearchRequest(
                null, // query
                new Laurus\TermQuery("kind", "cafe"), // lexicalQuery
                null, // vectorQuery
                $query, // filterQuery
                null, // fusion
                20, // limit
            );
            $this->assertSame(
                array_values(array_intersect($hits, $cafes)),
                $this->idsOf($idx->search($req)->getResults()),
                (string) $query
            );
        }
    }

    public function testGeoShapeRejectedWhenBuilt(): void
    {
        $cases = [
            "an exterior of 2 points" => [\ValueError::class, fn () => Laurus\GeoPolygonQuery::withinPolygon(
                "location",
                [["lat" => 0.0, "lon" => 0.0], ["lat" => 0.0, "lon" => 1.0]]
            )],
            "a hole of 2 points" => [\ValueError::class, fn () => Laurus\GeoPolygonQuery::withinPolygon(
                "location",
                self::GEO_SHAPE_EXTERIOR,
                [[["lat" => 15.0, "lon" => 35.0], ["lat" => 15.0, "lon" => 36.0]]]
            )],
            "a latitude out of range" => [\ValueError::class, fn () => Laurus\GeoPolygonQuery::withinPolygon(
                "location",
                [["lat" => 95.0, "lon" => 0.0], ["lat" => 0.0, "lon" => 1.0], ["lat" => 1.0, "lon" => 1.0]]
            )],
            "an edge across exactly 180 degrees" => [\ValueError::class, fn () => Laurus\GeoPolygonQuery::withinPolygon(
                "location",
                [["lat" => 0.0, "lon" => -90.0], ["lat" => 0.0, "lon" => 90.0], ["lat" => 10.0, "lon" => 90.0]]
            )],
            "a polyline edge between antipodes" => [\ValueError::class, fn () => Laurus\GeoPolylineQuery::withinDistance(
                "location",
                [["lat" => 0.0, "lon" => 0.0], ["lat" => 0.0, "lon" => 180.0]],
                1000.0
            )],
            "a polyline without vertices" => [\ValueError::class,
                fn () => Laurus\GeoPolylineQuery::withinDistance("location", [], 1000.0)],
            "a NaN coordinate in 3D" => [\ValueError::class, fn () => Laurus\Geo3dPolylineQuery::withinDistance(
                "position",
                [["x" => 0.0, "y" => 0.0, "z" => 0.0], ["x" => NAN, "y" => 0.0, "z" => 0.0]],
                100.0
            )],
            "a 3D polyline without vertices" => [\ValueError::class,
                fn () => Laurus\Geo3dPolylineQuery::withinDistance("position", [], 100.0)],
            "a vertex without its longitude" => [\ValueError::class,
                fn () => Laurus\GeoPolylineQuery::withinDistance("location", [["lat" => 1.0]], 1000.0)],
            "a vertex without its z" => [\ValueError::class,
                fn () => Laurus\Geo3dPolylineQuery::withinDistance("position", [["x" => 1.0, "y" => 2.0]], 100.0)],
            "a 3D exterior of 2 directions" => [\ValueError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                [self::ecef(0.0, 0.0), self::ecef(0.0, 10.0), self::ecef(0.0, 0.0, 1000.0)]
            )],
            "a 3D hole of 2 directions" => [\ValueError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                self::ring(self::GEO_SHAPE_EXTERIOR),
                [[self::ecef(15.0, 35.0), self::ecef(15.0, 36.0)]]
            )],
            "a 3D polygon not within a hemisphere" => [\ValueError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                [self::ecef(0.0, 0.0), self::ecef(0.0, 120.0), self::ecef(0.0, -120.0)]
            )],
            "a 3D polygon vertex at the center" => [\ValueError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                array_merge([["x" => 0.0, "y" => 0.0, "z" => 0.0]], self::ring(self::GEO_SHAPE_EXTERIOR))
            )],
            "a NaN coordinate of a 3D polygon" => [\ValueError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                array_merge(self::ring(self::GEO_SHAPE_EXTERIOR), [["x" => NAN, "y" => 0.0, "z" => 0.0]])
            )],
            "a 3D polygon vertex without its z" => [\ValueError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                array_merge(self::ring(self::GEO_SHAPE_EXTERIOR), [["x" => 1.0, "y" => 2.0]])
            )],
            "a 3D hole that is not an array" => [\TypeError::class, fn () => Laurus\Geo3dPolygonQuery::withinPolygon(
                "position",
                self::ring(self::GEO_SHAPE_EXTERIOR),
                ["a hole"]
            )],
            "a vertex that is not an array" => [\TypeError::class,
                fn () => Laurus\GeoPolylineQuery::withinDistance("location", ["10, 30"], 1000.0)],
            "a latitude that is not a number" => [\TypeError::class,
                fn () => Laurus\GeoPolylineQuery::withinDistance("location", [["lat" => "north", "lon" => 1.0]], 1000.0)],
        ];
        $wrong = [];
        foreach ($cases as $label => [$expected, $build]) {
            $thrown = null;
            try {
                $build();
            } catch (\Throwable $e) {
                $thrown = $e;
            }
            if ($thrown === null) {
                $wrong[] = "$label: accepted";
            } elseif (!($thrown instanceof $expected)) {
                $wrong[] = "$label: " . get_class($thrown) . ": " . $thrown->getMessage();
            }
        }
        $this->assertSame([], $wrong);
    }

    public function testGeoShapeToString(): void
    {
        $this->assertSame(
            "GeoPolygonQuery.withinPolygon(field='location', exterior=4 vertices, holes=1)",
            (string) $this->geoPolygon()
        );
        $this->assertSame(
            "GeoPolylineQuery.withinDistance(field='location', vertices=2, distanceM=200000)",
            (string) $this->geoPolyline()
        );
        $this->assertSame(
            "Geo3dPolylineQuery.withinDistance(field='position', vertices=3, distanceM=100)",
            (string) $this->geo3dPolyline()
        );
        $this->assertSame(
            "Geo3dPolygonQuery.withinPolygon(field='position', exterior=4 vertices, holes=1)",
            (string) $this->geo3dPolygon()
        );
    }

    // ── Vector search ───────────────────────────────────────────────────

    public function testVectorQuery(): void
    {
        $idx = $this->createVectorIndex();
        $q = new Laurus\VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]);
        $results = $idx->search($q)->getResults();
        $this->assertGreaterThanOrEqual(1, count($results));
        $this->assertEquals("doc1", $results[0]->getId());
    }

    // ── Hybrid search ───────────────────────────────────────────────────

    public function testSearchRequestLexicalOnly(): void
    {
        $idx = $this->createIndex();
        $req = new Laurus\SearchRequest(
            null, // query
            new Laurus\TermQuery("title", "rust"), // lexicalQuery
            null, // vectorQuery
            null, // filterQuery
            null, // fusion
        );
        $results = $idx->search($req)->getResults();
        $this->assertCount(1, $results);
    }

    public function testSearchRequestAppliesFilterQuery(): void
    {
        $idx = $this->createIndex();
        $query = "body:programming OR body:python";
        $this->assertSame(["doc1", "doc2"], $this->idsOf($idx->search($query)->getResults()));

        $req = new Laurus\SearchRequest(
            $query, // query
            null, // lexicalQuery
            null, // vectorQuery
            new Laurus\TermQuery("title", "rust"), // filterQuery
            null, // fusion
        );
        $this->assertSame(["doc1"], $this->idsOf($idx->search($req)->getResults()));
    }

    /**
     * Issue #1372: a DSL `query` given with `vectorQuery` keeps the DSL.
     */
    public function testSearchRequestDslWithVectorQuery(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addHnswField("embedding", 4);
        $idx = new Laurus\Index(null, $schema);
        // Reachable only through the DSL: it has no vector.
        $idx->putDocument("lexical", ["title" => "rust"]);
        // Reachable only through the vector: its title does not match.
        $idx->putDocument("vector", ["title" => "python", "embedding" => [0.1, 0.2, 0.3, 0.4]]);
        $idx->commit();
        $req = new Laurus\SearchRequest(
            "title:rust", // query
            null, // lexicalQuery
            new Laurus\VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]), // vectorQuery
            null, // filterQuery
            null, // fusion
            5, // limit
        );
        $this->assertSame(["lexical", "vector"], $this->idsOf($idx->search($req)->getResults()));
    }

    /**
     * Issue #1372: a `query` that cannot be combined is rejected, not dropped.
     */
    public function testSearchRequestRejectsQueryThatWouldBeDropped(): void
    {
        $idx = $this->createVectorIndex();
        $lexical = new Laurus\TermQuery("title", "rust");
        $vector = new Laurus\VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]);
        // [query, lexicalQuery, vectorQuery, expected hint]
        $cases = [
            ["title:rust", $lexical, null, "DSL"],
            ["title:rust", $lexical, $vector, "DSL"],
            [$lexical, null, $vector, "as `lexicalQuery`"],
            [$lexical, $lexical, null, "as `lexicalQuery`"],
            [$vector, $lexical, null, "as `vectorQuery`"],
            [$vector, null, $vector, "as `vectorQuery`"],
        ];
        foreach ($cases as $i => [$query, $lexicalQuery, $vectorQuery, $hint]) {
            try {
                $idx->search(new Laurus\SearchRequest($query, $lexicalQuery, $vectorQuery, null, null));
                $this->fail("case {$i}: expected ValueError");
            } catch (\ValueError $e) {
                $this->assertStringContainsString($hint, $e->getMessage(), "case {$i}");
            }
        }
    }

    /**
     * Issue #1372: an empty DSL is rejected with vectors as it is alone.
     */
    public function testSearchRequestRejectsEmptyDslWithVectorQuery(): void
    {
        $idx = $this->createVectorIndex();
        $req = new Laurus\SearchRequest(
            "", // query
            null, // lexicalQuery
            new Laurus\VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]), // vectorQuery
            null, // filterQuery
            null, // fusion
        );
        $this->expectException(\ValueError::class);
        $idx->search($req);
    }

    /**
     * Issue #1379: the documented parameter names work as named arguments.
     */
    public function testSearchRequestAcceptsNamedArguments(): void
    {
        $idx = $this->createVectorIndex();
        $req = new Laurus\SearchRequest(
            query: null,
            lexicalQuery: new Laurus\TermQuery("title", "rust"),
            vectorQuery: new Laurus\VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]),
            filterQuery: null,
            fusion: new Laurus\RRF(60.0),
            limit: 10,
            offset: 0,
        );
        $results = $idx->search($req)->getResults();
        $this->assertSame("doc1", $results[0]->getId());
    }

    /**
     * A request names only the arguments it sets: the first five default to
     * `null`, as the API reference writes them, and a request built so
     * searches like the same one with all five given (Issue #1613). They
     * used to be required.
     */
    public function testSearchRequestArgumentsCanBeLeftOut(): void
    {
        $idx = $this->createVectorIndex();
        $ids = fn (Laurus\SearchRequest $req) => $this->idsOf($idx->search($req)->getResults());
        $term = new Laurus\TermQuery("title", "rust");
        $vector = new Laurus\VectorQuery("embedding", [0.1, 0.2, 0.3, 0.4]);

        $this->assertSame(
            $ids(new Laurus\SearchRequest("title:rust", null, null, null, null)),
            $ids(new Laurus\SearchRequest(query: "title:rust"))
        );
        $this->assertSame(["doc1"], $ids(new Laurus\SearchRequest(query: "title:rust")));
        $this->assertSame(
            $ids(new Laurus\SearchRequest(null, $term, null, null, null)),
            $ids(new Laurus\SearchRequest(lexicalQuery: $term))
        );
        $this->assertSame(
            $ids(new Laurus\SearchRequest(null, $term, $vector, null, new Laurus\RRF(60.0))),
            $ids(new Laurus\SearchRequest(
                lexicalQuery: $term,
                vectorQuery: $vector,
                fusion: new Laurus\RRF(60.0),
            ))
        );
    }

    /**
     * A hybrid request on `title` and `vec` with the given fusion.
     */
    private function hybridFusionRequest(mixed $fusion): Laurus\SearchRequest
    {
        return new Laurus\SearchRequest(
            query: null,
            lexicalQuery: new Laurus\TermQuery("title", "rust"),
            vectorQuery: new Laurus\VectorQuery("vec", [1.0, 0.0]),
            filterQuery: null,
            fusion: $fusion,
            limit: 10,
            offset: 0,
        );
    }

    /**
     * Issue #1555: a fusion that was neither an RRF nor a WeightedSum was
     * dropped, so the search ran with the default RRF (k = 60). It now
     * throws a TypeError.
     */
    public function testSearchRequestRejectsAFusionOfAnotherType(): void
    {
        $cases = ["string" => "rrf", "array" => ["k" => 1.0], "int" => 42, "object" => new \stdClass()];
        $mismatches = [];
        foreach ($cases as $name => $fusion) {
            try {
                $this->hybridFusionRequest($fusion);
                $mismatches[] = "{$name}: no error";
            } catch (\TypeError $e) {
                if ($e->getMessage() !== "fusion must be a Laurus\\RRF or a Laurus\\WeightedSum") {
                    $mismatches[] = "{$name}: {$e->getMessage()}";
                }
            }
        }
        $this->assertSame([], $mismatches);
    }

    /**
     * Issue #1555: null, an RRF and a WeightedSum still choose the fusion.
     */
    public function testSearchRequestAppliesNullRrfAndWeightedSum(): void
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addFlatField("vec", 2);
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("a", ["title" => "rust a", "vec" => [1.0, 0.0]]);
        $idx->putDocument("b", ["title" => "rust b", "vec" => [0.0, 1.0]]);
        $idx->putDocument("c", ["title" => "python c", "vec" => [0.8, 0.6]]);
        $idx->commit();
        $scores = function (mixed $fusion) use ($idx): array {
            $out = [];
            foreach ($idx->search($this->hybridFusionRequest($fusion))->getResults() as $hit) {
                $out[$hit->getId()] = round($hit->getScore(), 6);
            }
            return $out;
        };

        $default = $scores(null);
        $this->assertSame($default, $scores(new Laurus\RRF(60.0)));
        $rrf1 = $scores(new Laurus\RRF(1.0));
        $this->assertSame(1.0, $rrf1["a"]);
        $this->assertNotSame($default, $rrf1);
        $weighted = $scores(new Laurus\WeightedSum(0.9, 0.1));
        $this->assertNotSame($default, $weighted);
        $this->assertNotSame($rrf1, $weighted);
    }

    // ── Fusion algorithms ───────────────────────────────────────────────

    public function testRRFRepr(): void
    {
        $rrf = new Laurus\RRF();
        $this->assertEquals("RRF(k=60)", (string)$rrf);
    }

    public function testWeightedSumRepr(): void
    {
        $ws = new Laurus\WeightedSum();
        $this->assertEquals("WeightedSum(lexical_weight=0.5, vector_weight=0.5)", (string)$ws);
    }

    /**
     * Issue #1384: the documented parameter names work as named arguments.
     */
    public function testWeightedSumAcceptsNamedArguments(): void
    {
        $ws = new Laurus\WeightedSum(lexicalWeight: 0.25, vectorWeight: 0.75);
        $this->assertEquals("WeightedSum(lexical_weight=0.25, vector_weight=0.75)", (string)$ws);
    }

    // ── Analysis pipeline ───────────────────────────────────────────────

    public function testWhitespaceTokenizer(): void
    {
        $tok = new Laurus\WhitespaceTokenizer();
        $tokens = $tok->tokenize("hello world foo");
        $this->assertCount(3, $tokens);
        $this->assertEquals("hello", $tokens[0]->getText());
        $this->assertEquals("world", $tokens[1]->getText());
        $this->assertEquals("foo", $tokens[2]->getText());
    }

    public function testSynonymDictionary(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["quick", "fast", "speedy"]);
        $this->assertNotNull($dict);
    }

    public function testSynonymGraphFilter(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["happy", "joyful"]);
        $tok = new Laurus\WhitespaceTokenizer();
        $tokens = $tok->tokenize("I am happy");
        $filter = new Laurus\SynonymGraphFilter($dict);
        $expanded = $filter->apply($tokens);
        $texts = array_map(fn($t) => $t->getText(), $expanded);
        $this->assertContains("happy", $texts);
        $this->assertContains("joyful", $texts);
    }

    /**
     * Issue #1384: the documented parameter names work as named arguments.
     */
    public function testSynonymGraphFilterAcceptsNamedArguments(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["happy", "joyful"]);
        $tokens = (new Laurus\WhitespaceTokenizer())->tokenize("I am happy");
        $filter = new Laurus\SynonymGraphFilter(dictionary: $dict, keepOriginal: false, boost: 1.0);
        $texts = array_map(fn($t) => $t->getText(), $filter->apply($tokens));
        $this->assertNotContains("happy", $texts);
        $this->assertContains("joyful", $texts);
    }

    /**
     * Issue #1780: a synonym carries `boost` on its first word only, and the
     * default of 1.0 weighs nothing, as `with_boost` does in Rust.
     */
    public function testSynonymGraphFilterWeighsEachSynonymOnItsFirstWord(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["ml", "machine learning"]);
        $tokenizer = new Laurus\WhitespaceTokenizer();
        $boosts = fn($filter) => array_map(
            fn($t) => [$t->getText(), round($t->getBoost(), 6)],
            $filter->apply($tokenizer->tokenize("ml tutorial")),
        );

        $this->assertSame(
            [["ml", 1.0], ["machine", 0.8], ["learning", 1.0], ["tutorial", 1.0]],
            $boosts(new Laurus\SynonymGraphFilter($dict, true, 0.8)),
        );
        $this->assertSame(
            [["ml", 1.0], ["machine", 1.0], ["learning", 1.0], ["tutorial", 1.0]],
            $boosts(new Laurus\SynonymGraphFilter($dict)),
        );
    }

    public function testTokenOffsetsAndType(): void
    {
        $tokens = (new Laurus\WhitespaceTokenizer())->tokenize("hello");
        $this->assertSame([0, 5], [$tokens[0]->getStartOffset(), $tokens[0]->getEndOffset()]);
        $this->assertSame("alphanum", $tokens[0]->getTokenType());
    }

    public function testSynonymGraphFilterKeepsOffsetsAndTokenTypes(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["ml", "machine learning"]);
        $filter = new Laurus\SynonymGraphFilter($dict);

        $tokens = (new Laurus\WhitespaceTokenizer())->tokenize("ml tutorial");
        $byText = [];
        foreach ($filter->apply($tokens) as $t) {
            $byText[$t->getText()] = $t;
        }

        // Each synonym token carries the offsets of the word it replaces.
        foreach (["ml", "machine", "learning"] as $text) {
            $this->assertSame([0, 2], [$byText[$text]->getStartOffset(), $byText[$text]->getEndOffset()]);
        }
        $this->assertSame([3, 11], [$byText["tutorial"]->getStartOffset(), $byText["tutorial"]->getEndOffset()]);
        $this->assertSame("alphanum", $byText["ml"]->getTokenType());
        $this->assertSame("alphanum", $byText["tutorial"]->getTokenType());
        $this->assertSame("synonym", $byText["machine"]->getTokenType());
        $this->assertSame("synonym", $byText["learning"]->getTokenType());
    }

    public function testSynonymGraphFilterDoesNotMatchAcrossAGap(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["東京大学", "東大"]);
        $filter = new Laurus\SynonymGraphFilter($dict);

        // CJK words must touch to form one word, and a space separates these.
        $tokens = (new Laurus\WhitespaceTokenizer())->tokenize("東京 大学");
        $texts = array_map(fn($t) => $t->getText(), $filter->apply($tokens));
        $this->assertSame(["東京", "大学"], $texts);
    }

    public function testSynonymGraphFilterMatchesAlphanumericWordsAcrossASpace(): void
    {
        $dict = new Laurus\SynonymDictionary();
        $dict->addSynonymGroup(["ml", "machine learning"]);
        $filter = new Laurus\SynonymGraphFilter($dict);

        $tokens = (new Laurus\WhitespaceTokenizer())->tokenize("machine learning");
        $texts = array_map(fn($t) => $t->getText(), $filter->apply($tokens));
        $this->assertContains("ml", $texts);
    }

    // ── Custom analyzers (Schema::addAnalyzer, Issue #1190) ───────────────
    //
    // Adapted from laurus-nodejs's schema_analyzer.spec.mjs. These
    // deliberately avoid the Lindera tokenizer: this repository ships no
    // Lindera dictionary. `whitespace`/`ngram`/`regex` tokenizers exercise
    // the same conversion code path without that dependency. Each
    // behavioural test proves the analyzer actually reached the query
    // engine (a deterministic search-result difference), not just that
    // addAnalyzer() didn't throw.

    public function testAddAnalyzerNgramEnablesSubstringMatch(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("ngram3", ["type" => "ngram", "min_gram" => 3, "max_gram" => 3]);
        $schema->addTextField("title", analyzer: "ngram3");
        $schema->addTextField("plain"); // default "standard" analyzer: whole-word tokens
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "hello", "plain" => "hello"]);
        $idx->commit();

        // "ell" is a substring of "hello", only reachable via 3-grams (hel/ell/llo).
        $this->assertCount(1, $idx->search("title:ell", 5)->getResults());
        $this->assertCount(0, $idx->search("plain:ell", 5)->getResults());
    }

    public function testAddAnalyzerTokenFiltersApplyLowercase(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("ws", ["type" => "whitespace"]);
        $schema->addAnalyzer("wsLower", ["type" => "whitespace"], null, [["type" => "lowercase"]]);
        $schema->addTextField("raw", analyzer: "ws");
        $schema->addTextField("lower", analyzer: "wsLower");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["raw" => "HELLO World", "lower" => "HELLO World"]);
        $idx->commit();

        $this->assertCount(0, $idx->search("raw:hello", 5)->getResults());
        $this->assertCount(1, $idx->search("lower:hello", 5)->getResults());
    }

    public function testAddAnalyzerCharFiltersApplyPatternReplace(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("dash", ["type" => "whitespace"]);
        $schema->addAnalyzer(
            "dashSplit",
            ["type" => "whitespace"],
            [["type" => "pattern_replace", "pattern" => "-", "replacement" => " "]],
        );
        $schema->addTextField("raw", analyzer: "dash");
        $schema->addTextField("split", analyzer: "dashSplit");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["raw" => "state-of-the-art", "split" => "state-of-the-art"]);
        $idx->commit();

        $this->assertCount(0, $idx->search("raw:art", 5)->getResults());
        $this->assertCount(1, $idx->search("split:art", 5)->getResults());
    }

    public function testAnalyzerNamesReturnsRegisteredNames(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("ws", ["type" => "whitespace"]);
        $this->assertEquals(["ws"], $schema->analyzerNames());
    }

    public function testAddAnalyzerRejectsUnknownTokenizerType(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/tokenizer/');
        $schema->addAnalyzer("bad", ["type" => "kuromoji"]);
    }

    public function testAddAnalyzerRejectsTokenizerMissingRequiredField(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/tokenizer/');
        $schema->addAnalyzer("bad", ["type" => "ngram", "min_gram" => 2]); // missing max_gram
    }

    public function testAddAnalyzerRejectsUnknownCharFilterTypeWithIndexedMessage(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/charFilters\[0\]/');
        $schema->addAnalyzer("bad", ["type" => "whitespace"], [["type" => "unknown_filter"]]);
    }

    public function testAddAnalyzerRejectsInvalidTokenFilterWithIndexedMessage(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/tokenFilters\[0\]/');
        $schema->addAnalyzer("bad", ["type" => "whitespace"], null, [["type" => "limit", "limit" => -1]]);
    }

    public function testAddAnalyzerAcceptsBooleanGapsOnRegexTokenizer(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("r", ["type" => "regex", "pattern" => "\\w+", "gaps" => true]);
        $this->assertEquals(["r"], $schema->analyzerNames());
    }

    public function testAddTextFieldWithUnregisteredAnalyzerNameFailsAtIndexBuild(): void
    {
        // addAnalyzer only validates the definition it is given; a text
        // field referencing a name that was never registered (or a typo)
        // is only caught when the schema is resolved into an Index, same
        // as every other binding.
        $schema = new Laurus\Schema();
        $schema->addTextField("title", analyzer: "does_not_exist");
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/Unknown analyzer/');
        new Laurus\Index(null, $schema);
    }

    // ── TOML I/O (Schema::fromToml/toToml, Issue #1294) ──────────────────
    //
    // Adapted from laurus-nodejs's schema_analyzer.spec.mjs. toToml emits
    // tables in sorted key order, so round trips are checked by field and
    // analyzer names plus a search that only the custom analyzer can
    // satisfy, not by comparing raw TOML text.

    private const SCHEMA_TOML = <<<'TOML'
        default_fields = ["title"]

        [analyzers.ngram3]
        tokenizer = { type = "ngram", min_gram = 3, max_gram = 3 }

        [fields.title.Text]
        indexed = true
        stored = true
        term_vectors = false
        analyzer = "ngram3"
        TOML;

    private static function tempSchemaPath(): string
    {
        return sys_get_temp_dir() . "/laurus_schema_" . uniqid() . ".toml";
    }

    public function testSchemaFromTomlLoadsAndSearches(): void
    {
        $schema = Laurus\Schema::fromToml(self::SCHEMA_TOML);
        $this->assertEquals(["title"], $schema->fieldNames());
        $this->assertEquals(["ngram3"], $schema->analyzerNames());

        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "hello"]);
        $idx->commit();
        $this->assertCount(1, $idx->search("title:ell", 5)->getResults());
    }

    public function testSchemaFromTomlFileLoadsSchema(): void
    {
        $path = self::tempSchemaPath();
        file_put_contents($path, self::SCHEMA_TOML);
        try {
            $schema = Laurus\Schema::fromTomlFile($path);
            $this->assertEquals(["title"], $schema->fieldNames());
        } finally {
            unlink($path);
        }
    }

    public function testSchemaFromTomlFileRejectsMissingFile(): void
    {
        $path = self::tempSchemaPath();
        // ValueError is not an Exception subclass, so this also proves the
        // I/O failure is not reported as a malformed schema.
        $this->expectException(\Exception::class);
        $this->expectExceptionMessageMatches('/' . preg_quote($path, '/') . '/');
        Laurus\Schema::fromTomlFile($path);
    }

    public function testSchemaFromTomlRejectsMalformedToml(): void
    {
        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches('/invalid schema TOML/');
        Laurus\Schema::fromToml("not = [valid");
    }

    public function testSchemaTomlRoundTripKeepsAnalyzer(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer(
            "ngram3",
            ["type" => "ngram", "min_gram" => 3, "max_gram" => 3],
            [["type" => "unicode_normalization", "form" => "nfkc"]],
            [["type" => "lowercase"]],
        );
        $schema->addTextField("title", analyzer: "ngram3");
        $schema->setDefaultFields(["title"]);

        $restored = Laurus\Schema::fromToml($schema->toToml());
        $this->assertEquals($schema->fieldNames(), $restored->fieldNames());
        $this->assertEquals($schema->analyzerNames(), $restored->analyzerNames());

        $idx = new Laurus\Index(null, $restored);
        $idx->putDocument("doc1", ["title" => "HELLO"]);
        $idx->commit();
        // Reachable only if both the ngram tokenizer and the lowercase
        // token filter survived the round trip.
        $this->assertCount(1, $idx->search("title:ell", 5)->getResults());
    }

    public function testSchemaTomlFileRoundTrip(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("ws", ["type" => "whitespace"]);
        $schema->addTextField("title", analyzer: "ws");

        $path = self::tempSchemaPath();
        try {
            $schema->toTomlFile($path);
            $restored = Laurus\Schema::fromTomlFile($path);
            $this->assertEquals($schema->fieldNames(), $restored->fieldNames());
            $this->assertEquals($schema->analyzerNames(), $restored->analyzerNames());
        } finally {
            unlink($path);
        }
    }

    // ── SearchResult ────────────────────────────────────────────────────

    public function testSearchResultDocument(): void
    {
        $idx = $this->createIndex();
        $results = $idx->search("title:rust")->getResults();
        $this->assertCount(1, $results);
        $doc = $results[0]->getDocument();
        $this->assertIsArray($doc);
        $this->assertEquals("Introduction to Rust", $doc["title"]);
    }

    // ── __toString ──────────────────────────────────────────────────────

    public function testTermQueryToString(): void
    {
        $q = new Laurus\TermQuery("title", "hello");
        $this->assertEquals("TermQuery(field='title', term='hello')", (string)$q);
    }

    public function testSearchResultToString(): void
    {
        $idx = $this->createIndex();
        $results = $idx->search("title:rust")->getResults();
        $str = (string)$results[0];
        $this->assertStringContainsString("SearchResult(", $str);
        $this->assertStringContainsString("doc1", $str);
    }

    // ── searchBatch (Phase 3e of #648, issue #720) ───────────────────────

    /**
     * Return a fresh in-memory index with three indexed documents — used
     * specifically by the searchBatch tests to provide three distinct
     * query targets.
     */
    private function createBatchIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addTextField("body");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "Introduction to Rust", "body" => "Systems programming language."]);
        $idx->putDocument("doc2", ["title" => "Python for Data Science", "body" => "Data analysis with Python."]);
        $idx->putDocument("doc3", ["title" => "Distributed Systems", "body" => "Engineering at scale."]);
        $idx->commit();
        return $idx;
    }

    public function testSearchBatchEmpty(): void
    {
        $idx = $this->createBatchIndex();
        $results = $idx->searchBatch([]);
        $this->assertSame([], $results);
    }

    public function testSearchBatchSingleQueryMatchesSearch(): void
    {
        $idx = $this->createBatchIndex();
        $serial = $idx->search("title:rust", 5)->getResults();
        $batch = $idx->searchBatch(["title:rust"], 5);

        $this->assertCount(1, $batch);
        $this->assertCount(count($serial), $batch[0]->getResults());
        foreach ($serial as $i => $s) {
            $this->assertEquals($s->getId(), $batch[0]->getResults()[$i]->getId());
        }
    }

    public function testSearchBatchMultiQueryPreservesOrder(): void
    {
        $idx = $this->createBatchIndex();
        $queries = ["title:rust", "body:python", "title:distributed"];
        $expectedTopIds = ["doc1", "doc2", "doc3"];

        $batch = $idx->searchBatch($queries, 5);
        $this->assertCount(count($queries), $batch);

        foreach ($queries as $i => $q) {
            $this->assertGreaterThanOrEqual(1, count($batch[$i]->getResults()), "expected at least 1 hit for $q");
            $this->assertEquals($expectedTopIds[$i], $batch[$i]->getResults()[0]->getId());
        }
    }

    /**
     * Issues #1553 and #1627: a query the engine rejects throws the
     * \ValueError that search() throws for it, its message starting with
     * the query's position.
     */
    public function testSearchBatchEngineErrorNamesTheQuery(): void
    {
        $idx = $this->createBatchIndex();
        $single = null;
        try {
            $idx->search("nosuch:rust");
        } catch (\ValueError $e) {
            $single = $e->getMessage();
        }
        $this->assertNotNull($single, "search() must throw a ValueError");

        try {
            $idx->searchBatch(["title:rust", "nosuch:rust"]);
            $this->fail("searchBatch() must throw a ValueError");
        } catch (\ValueError $e) {
            $this->assertStringContainsString("unknown field", $e->getMessage());
            $this->assertSame("queries[1]: {$single}", $e->getMessage());
        }
    }

    /**
     * Issue #1627: a query that cannot be converted throws the exception
     * search() throws for it, of the same class and code, its message
     * starting with the query's position. The position counts the elements
     * in order, whatever the array's keys. A \ValueError (a SearchRequest
     * whose DSL `query` is combined with `lexicalQuery`) stays one.
     */
    public function testSearchBatchConversionErrorNamesTheQuery(): void
    {
        $idx = $this->createBatchIndex();
        $lexical = new Laurus\TermQuery("title", "rust");
        $cases = [
            "not a query" => 42,
            "a SearchRequest build rejects" => new Laurus\SearchRequest("title:rust", $lexical, null, null, null),
        ];
        foreach ($cases as $label => $query) {
            $single = null;
            try {
                $idx->search($query);
            } catch (\Throwable $e) {
                $single = $e;
            }
            $this->assertNotNull($single, "{$label}: search() must throw");

            try {
                $idx->searchBatch(["first" => "title:rust", "second" => $query]);
                $this->fail("{$label}: searchBatch() must throw");
            } catch (\Throwable $e) {
                $this->assertSame(get_class($single), get_class($e), $label);
                $this->assertSame($single->getCode(), $e->getCode(), $label);
                $this->assertSame("queries[1]: {$single->getMessage()}", $e->getMessage(), $label);
            }
        }
    }

    public function testSearchBatchWithQueryObjects(): void
    {
        $idx = $this->createBatchIndex();
        $queries = [
            new Laurus\TermQuery("title", "rust"),
            new Laurus\TermQuery("body", "python"),
        ];
        $batch = $idx->searchBatch($queries, 5);

        $this->assertCount(2, $batch);
        $this->assertEquals("doc1", $batch[0]->getResults()[0]->getId());
        $this->assertEquals("doc2", $batch[1]->getResults()[0]->getId());
    }

    public function testSearchBatchNoMatchReturnsEmptyInnerArray(): void
    {
        $idx = $this->createBatchIndex();
        $queries = ["title:rust", "title:nonexistent_xyz"];
        $batch = $idx->searchBatch($queries, 5);

        $this->assertCount(2, $batch);
        $this->assertGreaterThanOrEqual(1, count($batch[0]->getResults()));
        $this->assertSame([], $batch[1]->getResults());
    }

    public function testSearchBatchLimitPerQuery(): void
    {
        $idx = $this->createBatchIndex();
        $queries = ["body:programming OR body:data", "body:programming OR body:data"];
        $batch = $idx->searchBatch($queries, 1);

        $this->assertCount(2, $batch);
        foreach ($batch as $response) {
            $this->assertLessThanOrEqual(1, count($response->getResults()));
        }
    }

    // ── Highlighting (Issue #1134) ─────────────────────────────────────────

    /**
     * Return a fresh in-memory index with one document whose body contains
     * "Rust", for highlight assertions.
     */
    private function createHighlightIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addTextField("body");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", [
            "title" => "Introduction to Rust",
            "body" => "Rust is a systems programming language.",
        ]);
        $idx->commit();
        return $idx;
    }

    public function testHighlightListReturnsFragments(): void
    {
        $idx = $this->createHighlightIndex();
        $results = $idx->search("body:rust", 10, 0, ["body"])->getResults();

        $this->assertCount(1, $results);
        $fragments = $results[0]->getHighlights()["body"];
        $this->assertCount(1, $fragments);
        $this->assertStringContainsString("<mark>Rust</mark>", $fragments[0]);
    }

    public function testHighlightOmittedLeavesHighlightsEmpty(): void
    {
        $idx = $this->createHighlightIndex();
        $results = $idx->search("body:rust")->getResults();

        $this->assertCount(1, $results);
        $this->assertSame([], $results[0]->getHighlights());
    }

    public function testHighlightUnrequestedFieldIsAbsent(): void
    {
        $idx = $this->createHighlightIndex();
        $results = $idx->search("body:rust", 10, 0, ["body"])->getResults();

        $this->assertArrayNotHasKey("title", $results[0]->getHighlights());
    }

    public function testHighlightAssociativeArrayAppliesConfig(): void
    {
        $idx = $this->createHighlightIndex();
        $results = $idx->search("body:rust", 10, 0, ["fields" => ["body"], "tag" => "em", "max_fragments" => 2])->getResults();

        $fragment = $results[0]->getHighlights()["body"][0];
        $this->assertStringContainsString("<em>Rust</em>", $fragment);
        $this->assertStringNotContainsString("<mark>", $fragment);
    }

    public function testHighlightAssociativeArrayRequiresFieldsKey(): void
    {
        $idx = $this->createHighlightIndex();
        $this->expectException(\Exception::class);
        $idx->search("body:rust", 10, 0, ["max_fragments" => 2]);
    }

    public function testSearchBatchAppliesHighlightToEveryQuery(): void
    {
        $idx = $this->createHighlightIndex();
        // Both queries target "body" so the requested "body" highlight
        // applies to both under the default requireFieldMatch = true.
        $batch = $idx->searchBatch(["body:rust", "body:programming"], 10, 0, ["body"]);

        $this->assertCount(2, $batch);
        foreach ($batch as $response) {
            $results = $response->getResults();
            $this->assertCount(1, $results);
            $this->assertStringContainsString("<mark>", $results[0]->getHighlights()["body"][0]);
        }
    }

    public function testSearchRequestHighlightMatchesSearchArgument(): void
    {
        $idx = $this->createHighlightIndex();
        $viaArgument = $idx->search("body:rust", 10, 0, ["body"])->getResults();
        // SearchRequest's constructor args before `highlight` have no PHP
        // default (only `limit`/`offset` do), so they must all be passed
        // positionally here, same as the existing SearchRequest tests above.
        $request = new Laurus\SearchRequest("body:rust", null, null, null, null, 10, 0, ["body"]);
        $viaRequest = $idx->search($request)->getResults();

        $this->assertEquals($viaArgument[0]->getHighlights(), $viaRequest[0]->getHighlights());
    }

    /**
     * Issue #1609: these parameters were cast with `as usize` or `as u64`, so
     * a negative limit returned every hit and a negative offset none. A
     * negative value now throws a ValueError naming the parameter, while 0
     * still works.
     */
    public function testUnsignedIntegerParametersRejectANegativeValue(): void
    {
        $idx = $this->createHighlightIndex();
        $highlight = fn(string $key, int $v) =>
            $idx->search("body:rust", 10, 0, ["fields" => ["body"], $key => $v]);
        $calls = [
            "Index::search: limit" => fn(int $v) => $idx->search("body:rust", $v),
            "Index::search: offset" => fn(int $v) => $idx->search("body:rust", 10, $v),
            "Index::searchBatch: limit" => fn(int $v) => $idx->searchBatch(["body:rust"], $v),
            "Index::searchBatch: offset" => fn(int $v) => $idx->searchBatch(["body:rust"], 10, $v),
            "SearchRequest: limit" =>
                fn(int $v) => new Laurus\SearchRequest("body:rust", null, null, null, null, $v),
            "SearchRequest: offset" =>
                fn(int $v) => new Laurus\SearchRequest("body:rust", null, null, null, null, 10, $v),
            "highlight: max_fragments" => fn(int $v) => $highlight("max_fragments", $v),
            "highlight: fragment_size" => fn(int $v) => $highlight("fragment_size", $v),
            "highlight: max_analyzed_chars" => fn(int $v) => $highlight("max_analyzed_chars", $v),
            "WalSyncPolicy::group: maxRecords" => fn(int $v) => Laurus\WalSyncPolicy::group($v),
            "WalSyncPolicy::group: maxBytes" => fn(int $v) => Laurus\WalSyncPolicy::group(null, $v),
            "WalSyncPolicy::group: maxIntervalMs" =>
                fn(int $v) => Laurus\WalSyncPolicy::group(null, null, $v),
        ];
        $wrong = [];
        foreach ($calls as $param => $call) {
            foreach ([-1, PHP_INT_MIN] as $value) {
                try {
                    $call($value);
                    $wrong[] = "$param $value: no error";
                } catch (\ValueError $e) {
                    $expected = "$param must be at least 0, got $value";
                    if ($e->getMessage() !== $expected) {
                        $wrong[] = "$param $value: " . $e->getMessage();
                    }
                }
            }
            try {
                $call(0);
            } catch (\Throwable $e) {
                $wrong[] = "$param 0: " . $e->getMessage();
            }
        }
        $this->assertSame([], $wrong);
    }

    /**
     * Issue #1493: the vector field parameters were cast with `as usize`, so
     * -1 became 18446744073709551615 in the schema. A negative value now
     * throws a ValueError naming the parameter, while 0 is still accepted by
     * the call (the engine's checks reject it where they do).
     */
    public function testVectorFieldParametersRejectANegativeValue(): void
    {
        $hnsw = fn(...$args) => (new Laurus\Schema())->addHnswField("v", ...$args);
        $ivf = fn(...$args) => (new Laurus\Schema())->addIvfField("v", ...$args);
        $calls = [
            "Schema::addHnswField: dimension" => fn(int $v) => $hnsw($v),
            "Schema::addHnswField: m" => fn(int $v) => $hnsw(8, null, $v),
            "Schema::addHnswField: efConstruction" => fn(int $v) => $hnsw(8, null, 16, $v),
            "Schema::addHnswField: defaultEfSearch" => fn(int $v) => $hnsw(8, null, 16, 200, $v),
            "Schema::addHnswField: subvectorCount" =>
                fn(int $v) => $hnsw(8, null, 16, 200, null, null, "product_quantization", $v),
            "Schema::addFlatField: dimension" =>
                fn(int $v) => (new Laurus\Schema())->addFlatField("v", $v),
            "Schema::addIvfField: dimension" => fn(int $v) => $ivf($v),
            "Schema::addIvfField: nClusters" => fn(int $v) => $ivf(8, null, $v),
            "Schema::addIvfField: nProbe" => fn(int $v) => $ivf(8, null, 100, $v),
        ];
        $wrong = [];
        foreach ($calls as $param => $call) {
            foreach ([-1, PHP_INT_MIN] as $value) {
                try {
                    $call($value);
                    $wrong[] = "$param $value: no error";
                } catch (\ValueError $e) {
                    $expected = "$param must be at least 0, got $value";
                    if ($e->getMessage() !== $expected) {
                        $wrong[] = "$param $value: " . $e->getMessage();
                    }
                }
            }
            try {
                $call(0);
            } catch (\Throwable $e) {
                $wrong[] = "$param 0: " . $e->getMessage();
            }
        }
        $this->assertSame([], $wrong);
    }

    // ── HNSW quantizer / rerank_storage options (#797) ────────────────────
    //
    // These assert the values configured on addHnswField actually reach the
    // Rust core via deterministic observables, not merely that search
    // succeeds. addHnswField is positional:
    //   (name, dimension, distance, m, efConstruction, defaultEfSearch,
    //    embedder, quantizer, subvectorCount, rerankStorage)

    /**
     * Recursively collect files under $dir whose name ends with $suffix.
     */
    private function findFilesBySuffix(string $dir, string $suffix): array
    {
        $found = [];
        $it = new RecursiveIteratorIterator(
            new RecursiveDirectoryIterator($dir, FilesystemIterator::SKIP_DOTS)
        );
        foreach ($it as $file) {
            if (str_ends_with($file->getFilename(), $suffix)) {
                $found[] = $file->getPathname();
            }
        }
        return $found;
    }

    public function testRerankStorageF32WritesSidecar(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_rerank_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addHnswField("embedding", 4, null, 16, 200, null, null, null, null, "f32");
        $idx = new Laurus\Index($dir, $schema);
        $idx->putDocument("doc1", ["embedding" => [0.1, 0.2, 0.3, 0.4]]);
        $idx->putDocument("doc2", ["embedding" => [0.9, 0.8, 0.7, 0.6]]);
        $idx->commit();

        $this->assertNotEmpty(
            $this->findFilesBySuffix($dir, ".hnsw.f32"),
            "rerank_storage 'f32' must write a .hnsw.f32 sidecar"
        );
    }

    public function testNoRerankStorageWritesNoSidecar(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_norerank_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addHnswField("embedding", 4);
        $idx = new Laurus\Index($dir, $schema);
        $idx->putDocument("doc1", ["embedding" => [0.1, 0.2, 0.3, 0.4]]);
        $idx->putDocument("doc2", ["embedding" => [0.9, 0.8, 0.7, 0.6]]);
        $idx->commit();

        $this->assertEmpty($this->findFilesBySuffix($dir, ".hnsw.f32"));
    }

    public function testProductQuantizationBuildsAndSearches(): void
    {
        $schema = new Laurus\Schema();
        // PQ is an L2 quantizer, so use Euclidean (matching the core's
        // test_hnsw_pq_search_returns_corpus_neighbour).
        $schema->addHnswField("embedding", 4, "euclidean", 16, 200, null, null, "product_quantization", 2, null);
        $idx = new Laurus\Index(null, $schema);
        // Stable two-cluster corpus mirroring the core (issue #730), sized
        // to 128 points per cluster (256 total) so the segment meets the PQ
        // min-train threshold (#880: smaller PQ-configured segments are
        // written as Scalar8Bit and would not exercise PQ training at all).
        $nearBase = [10.0, 10.0, 20.0, 20.0];
        $farBase = [-100.0, -100.0, -200.0, -200.0];
        for ($i = 0; $i < 128; $i++) {
            $off = [
                ($i % 8) * 0.04 - 0.14,
                (intdiv($i, 8) % 8) * 0.04 - 0.14,
                (intdiv($i, 64) % 8) * 0.04 - 0.14,
                ($i % 16) * 0.04 - 0.32,
            ];
            $near = [];
            $far = [];
            foreach ($nearBase as $j => $b) {
                $near[] = $b + $off[$j];
            }
            foreach ($farBase as $j => $b) {
                $far[] = $b + $off[$j];
            }
            $idx->putDocument("near$i", ["embedding" => $near]);
            $idx->putDocument("far$i", ["embedding" => $far]);
        }
        $idx->commit();

        $q = new Laurus\VectorQuery("embedding", $nearBase);
        $results = $idx->search($q, 3)->getResults();
        $this->assertCount(3, $results);
        foreach ($results as $r) {
            $this->assertStringStartsWith("near", $r->getId());
        }
    }

    public function testPqSubvectorCountMustDivideDimension(): void
    {
        $schema = new Laurus\Schema();
        $schema->addHnswField("embedding", 4, null, 16, 200, null, null, "product_quantization", 3, null);
        // The core rejects the field when the index is built (Issue #1491).
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/subvector_count 3 must divide dimension 4/');
        new Laurus\Index(null, $schema);
    }

    public function testUnknownQuantizerRejected(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $schema->addHnswField("embedding", 4, null, 16, 200, null, null, "bogus");
    }

    public function testPqRequiresSubvectorCount(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $schema->addHnswField("embedding", 4, null, 16, 200, null, null, "product_quantization");
    }

    public function testSubvectorCountRejectedForScalar(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $schema->addHnswField("embedding", 4, null, 16, 200, null, null, null, 2);
    }

    public function testUnknownRerankStorageRejected(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $schema->addHnswField("embedding", 4, null, 16, 200, null, null, null, null, "bogus");
    }

    // addFlatField is positional:
    //   (name, dimension, distance, embedder, baseWeight, quantizer)

    public function testPqRejectedForFlatField(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $this->expectExceptionMessageMatches('/only supported by HNSW/');
        $schema->addFlatField("embedding", 4, null, null, 1.0, "product_quantization");
    }

    // ── Float16 quantizer (#623) ──────────────────────────────────────────

    /**
     * Index a corpus whose two closest documents share one int8 code and
     * assert that the exact match ranks first.
     *
     * `low` / `high` stretch the segment's int8 range to [-100, 100] (step
     * ~0.78), so `a` and `b` tie under the default quantizer; Float16 keeps
     * them apart, so the exact match `b` must rank first.
     */
    private function assertFloat16RanksExactMatchFirst(Laurus\Schema $schema): void
    {
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("low", ["embedding" => [-100.0, -100.0]]);
        $idx->putDocument("high", ["embedding" => [100.0, 100.0]]);
        $idx->putDocument("a", ["embedding" => [0.2, 0.0]]);
        $idx->putDocument("b", ["embedding" => [0.25, 0.0]]);
        $idx->commit();

        $results = $idx->search(new Laurus\VectorQuery("embedding", [0.25, 0.0]), 2)->getResults();
        $this->assertSame(["b", "a"], array_map(fn ($r) => $r->getId(), $results));
    }

    public function testFloat16HnswFieldRanksNearestFirst(): void
    {
        $schema = new Laurus\Schema();
        $schema->addHnswField("embedding", 2, "euclidean", 16, 200, null, null, "float16");
        $this->assertFloat16RanksExactMatchFirst($schema);
    }

    public function testFloat16FlatFieldRanksNearestFirst(): void
    {
        $schema = new Laurus\Schema();
        $schema->addFlatField("embedding", 2, "euclidean", null, 1.0, "float16");
        $this->assertFloat16RanksExactMatchFirst($schema);
    }

    // ── WAL group-commit / WalSyncPolicy (#820) ───────────────────────────

    public function testIndexWithGroupCommitWalPolicy(): void
    {
        // An index built with a group-commit policy must still behave
        // identically: documents survive flushWal() + commit() and remain
        // retrievable.
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema, Laurus\WalSyncPolicy::group());

        $idx->putDocument("doc1", ["title" => "Hello"]);
        // flushWal() forces the WAL durable without materializing the index.
        $idx->flushWal();
        // commit() makes the document searchable / retrievable.
        $idx->commit();

        $docs = $idx->getDocuments("doc1");
        $this->assertCount(1, $docs);
        $this->assertEquals("Hello", $docs[0]["title"]);
    }

    public function testFlushWalUnderPerRecordPolicy(): void
    {
        // flushWal() is also valid under the default per-record policy, where
        // it is effectively a no-op since every append is already durable.
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema, Laurus\WalSyncPolicy::perRecord());

        $idx->putDocument("doc1", ["title" => "World"]);
        $idx->flushWal();
        $idx->commit();

        $docs = $idx->getDocuments("doc1");
        $this->assertCount(1, $docs);
    }

    public function testWalSyncPolicyFactoriesAccepted(): void
    {
        // Both factories build a value object that the Index constructor
        // accepts. group() with explicit thresholds + interval must also work.
        $perRecord = Laurus\WalSyncPolicy::perRecord();
        $this->assertNotNull($perRecord);

        $group = Laurus\WalSyncPolicy::group(256, 4096, 1000);
        $this->assertNotNull($group);

        $schema = new Laurus\Schema();
        $schema->addTextField("title");

        $idx1 = new Laurus\Index(null, $schema, $perRecord);
        $this->assertNotNull($idx1);

        $idx2 = new Laurus\Index(null, $schema, $group);
        $this->assertNotNull($idx2);
    }

    public function testWalSyncPolicyDefaultsOmittedConstruct(): void
    {
        // Omitting walSyncPolicy entirely keeps the existing behavior
        // (per-record durability), preserving backward compatibility.
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema);
        $idx->putDocument("doc1", ["title" => "Backward compatible"]);
        $idx->commit();
        $this->assertCount(1, $idx->getDocuments("doc1"));
    }

    // ── Auto-commit / CommitPolicy (#893) ─────────────────────────────────

    public function testCommitPolicyFactoriesAccepted(): void
    {
        // Both factories build a value object that the Index constructor
        // accepts as the 4th argument. everyDocs(0) is valid (== manual).
        $manual = Laurus\CommitPolicy::manual();
        $this->assertNotNull($manual);

        $auto = Laurus\CommitPolicy::everyDocs(100);
        $this->assertNotNull($auto);

        $this->assertNotNull(Laurus\CommitPolicy::everyDocs(0));

        $schema = new Laurus\Schema();
        $schema->addTextField("title");

        $idx1 = new Laurus\Index(null, $schema, null, $manual);
        $this->assertNotNull($idx1);

        $idx2 = new Laurus\Index(null, $schema, null, $auto);
        $this->assertNotNull($idx2);
    }

    public function testCommitPolicyIntervalMsAccepted(): void
    {
        // intervalMs (#892) builds a value object that the Index constructor
        // accepts as the 4th argument.
        $interval = Laurus\CommitPolicy::intervalMs(1000);
        $this->assertNotNull($interval);

        $schema = new Laurus\Schema();
        $schema->addTextField("title");

        $idx = new Laurus\Index(null, $schema, null, Laurus\CommitPolicy::intervalMs(1000));
        $this->assertNotNull($idx);
    }

    public function testEveryDocsAutoCommitEndToEnd(): void
    {
        // An index built with everyDocs(1) is wired end-to-end: a document is
        // retrievable with no explicit commit() from the caller.
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index(null, $schema, null, Laurus\CommitPolicy::everyDocs(1));
        $idx->putDocument("d1", ["title" => "Auto"]);
        $this->assertCount(1, $idx->getDocuments("d1"));
    }

    // ── Limits of the query caches (Issue #2105) ──────────────────────────
    //
    // What the caches take is not visible from PHP, so these tests cover the
    // value object and that an index opens and searches with it.

    public function testQueryCacheLimitsKeepTheDefaultOfAnOmittedLimit(): void
    {
        $mib = 1024 * 1024;
        $read = fn ($limits) => [$limits->getMaxCacheMemory(), $limits->getMaxFilterCacheMemory()];
        $this->assertSame([512 * $mib, 128 * $mib], $read(new Laurus\QueryCacheLimits()));
        $this->assertSame([8192 * $mib, 128 * $mib], $read(new Laurus\QueryCacheLimits(8192 * $mib)));
        $limits = new Laurus\QueryCacheLimits(null, 0);
        $this->assertSame([512 * $mib, 0], $read($limits));
        $this->assertSame(
            "QueryCacheLimits(maxCacheMemory=536870912, maxFilterCacheMemory=0)",
            (string) $limits
        );
    }

    public function testQueryCacheLimitsRefuseANegativeNumber(): void
    {
        $cases = [
            "maxCacheMemory" => fn () => new Laurus\QueryCacheLimits(-1),
            "maxFilterCacheMemory" => fn () => new Laurus\QueryCacheLimits(null, -1),
        ];
        foreach ($cases as $name => $build) {
            $e = $this->thrownBy($build);
            $this->assertInstanceOf(\ValueError::class, $e, $name);
            $this->assertSame("QueryCacheLimits: $name must be at least 0, got -1", $e->getMessage());
        }
    }

    public function testSearchesMatchTheSameDocumentsWhateverTheQueryCacheLimits(): void
    {
        $cases = [
            "null" => null,
            "default" => new Laurus\QueryCacheLimits(),
            "small" => new Laurus\QueryCacheLimits(4096, 4096),
            "off" => new Laurus\QueryCacheLimits(0, 0),
        ];
        foreach ($cases as $label => $limits) {
            $schema = new Laurus\Schema();
            $schema->addTextField("title");
            $idx = new Laurus\Index(null, $schema, null, null, $limits);
            foreach (["a", "b", "c"] as $id) {
                $idx->putDocument($id, ["title" => "rust $id"]);
                $idx->commit();
            }
            // The second search is the one that the caches may answer.
            for ($i = 0; $i < 2; $i++) {
                $ids = $this->idsOf($idx->search("title:rust", 10)->getResults());
                sort($ids);
                $this->assertSame(["a", "b", "c"], $ids, $label);
            }
        }
    }

    // ── Index directory layout (Issue #1059) ──────────────────────────────
    //
    // Before this change, `new Laurus\Index($path)` wrote segment files
    // directly under $path, incompatible with laurus-cli's
    // <path>/schema.toml + <path>/store/ convention. These tests verify the
    // new shared layout: schema auto-persistence, auto-loading on reopen,
    // the reopen-with-schema conflict error, and legacy-layout detection.

    public function testFileBackedIndexWritesSchemaTomlAndStore(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addTextField("title");

        new Laurus\Index($dir, $schema);

        $this->assertFileExists($dir . "/schema.toml");
        $this->assertDirectoryExists($dir . "/store");
        // No stray top-level segment directories from the old flat layout.
        $this->assertDirectoryDoesNotExist($dir . "/lexical");
    }

    public function testReopenWithoutSchemaLoadsPersistedSchemaAndData(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->setDefaultFields(["title"]);

        $idx = new Laurus\Index($dir, $schema);
        $idx->putDocument("doc1", ["title" => "hello world"]);
        $idx->commit();
        $idx->close();

        $reopened = new Laurus\Index($dir);
        $results = $reopened->search("title:hello", 5)->getResults();
        $this->assertCount(1, $results);
    }

    public function testReopenWithExplicitSchemaThrowsValueError(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        new Laurus\Index($dir, $schema);

        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches('/schema\.toml/');
        new Laurus\Index($dir, $schema);
    }

    public function testReopenWithNoSchemaAtAllSucceeds(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        // First call with no schema creates an empty-schema index (unchanged
        // default behavior); reopening it (also with no schema) must not
        // throw.
        $first = new Laurus\Index($dir);
        $first->close();
        $idx = new Laurus\Index($dir);
        $this->assertNotNull($idx);
    }

    public function testLegacyFlatLayoutIsRejected(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        // Simulate a directory written by a laurus-php version predating
        // Issue #1059: segment files directly under the path, no
        // schema.toml.
        file_put_contents($dir . "/engine.wal", "");

        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches('/pre-Issue-1059/');
        new Laurus\Index($dir);
    }

    public function testNewEmptyDirectoryIsNotTreatedAsLegacy(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        // A directory that merely exists but has no laurus files at all is a
        // normal fresh-create case, not a legacy-layout error.
        new Laurus\Index($dir);
        $this->assertFileExists($dir . "/schema.toml");
    }

    public function testStoreLeftWithoutSchemaTomlIsRejectedAndKept(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        // Issue #1560: a store/ whose schema.toml was removed by hand, or by
        // a rollback that failed to remove store/, may hold the documents of
        // an earlier index, so it must be neither reused nor removed.
        mkdir($dir . "/store", 0777, true);
        file_put_contents($dir . "/store/stale", "");

        try {
            new Laurus\Index($dir);
            $this->fail("a store/ left without schema.toml must be rejected");
        } catch (\ValueError $e) {
            $this->assertMatchesRegularExpression(
                '#has no schema\.toml but has a store/#',
                $e->getMessage()
            );
        }
        $this->assertFileDoesNotExist($dir . "/schema.toml");
        $this->assertFileExists($dir . "/store/stale");
    }

    // ── Build-failure cleanup (Issue #1308) ───────────────────────────────
    //
    // `schema.toml` and `store/` are written before the `Engine` is built,
    // so before this fix a build-time failure (e.g. analyzer resolution
    // against a malformed regex) left both on disk with nothing to clean
    // them up -- a retry at the same path then failed with a confusing
    // "reopen" error instead of the original problem.

    // `addAnalyzer` only validates shape (Issue #1057); a malformed regex
    // pattern is only caught when the analyzer is compiled, which happens
    // while building the `Engine` -- i.e. inside `new Laurus\Index(...)`,
    // not `addAnalyzer` itself. Written as TOML (rather than
    // `addAnalyzer`/`addTextField`) so the malformed pattern survives
    // schema persistence unchanged.
    private const MALFORMED_REGEX_SCHEMA_TOML = <<<'TOML'
        [analyzers.bad]
        tokenizer = { type = "regex", pattern = "(" }

        [fields.body.Text]
        analyzer = "bad"
        TOML;

    public function testFailedBuildLeavesNoSchemaTomlAndRetrySucceeds(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_rollback_" . uniqid();
        // No mkdir(): $dir does not exist yet, so a build failure must
        // remove the whole directory this call created, not just
        // schema.toml/store/ within it.
        $badSchema = Laurus\Schema::fromToml(self::MALFORMED_REGEX_SCHEMA_TOML);

        try {
            new Laurus\Index($dir, $badSchema);
            $this->fail("a malformed regex analyzer was accepted");
        } catch (\ValueError $e) {
            // The caller's mistake (Issue #1730).
            $this->assertStringContainsString(
                "Failed to resolve analyzer for field 'body'",
                $e->getMessage()
            );
        }
        $this->assertDirectoryDoesNotExist($dir, "a build failure in a directory this call created must leave nothing behind");

        // Retrying at the same path must not be blocked by anything the
        // failed attempt left behind.
        new Laurus\Index($dir);
        $this->assertFileExists($dir . "/schema.toml");
    }

    public function testRetryAfterFailedBuildSucceedsWithAFixedSchema(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_rollback_" . uniqid();
        mkdir($dir);
        $badSchema = Laurus\Schema::fromToml(self::MALFORMED_REGEX_SCHEMA_TOML);

        try {
            new Laurus\Index($dir, $badSchema);
            $this->fail("a malformed regex analyzer was accepted");
        } catch (\ValueError $e) {
            // The caller's mistake (Issue #1730).
            $this->assertStringContainsString(
                "Failed to resolve analyzer for field 'body'",
                $e->getMessage()
            );
        }
        $this->assertFileDoesNotExist($dir . "/schema.toml");
        $this->assertDirectoryDoesNotExist($dir . "/store");

        // A retry at the same path with a fixed schema must fully succeed --
        // not merely construct without throwing, but actually index and
        // serve a search.
        $fixedSchema = new Laurus\Schema();
        $fixedSchema->addTextField("body");
        $idx = new Laurus\Index($dir, $fixedSchema);
        $idx->putDocument("doc1", ["body" => "hello world"]);
        $idx->commit();
        $this->assertCount(1, $idx->search("body:hello", 5)->getResults());
    }

    public function testFailedBuildInAPreExistingDirectoryKeepsUnrelatedFiles(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_rollback_" . uniqid();
        mkdir($dir);
        // An unrelated file already in the directory before the failed
        // attempt.
        file_put_contents($dir . "/README.txt", "keep me");
        $badSchema = Laurus\Schema::fromToml(self::MALFORMED_REGEX_SCHEMA_TOML);

        try {
            new Laurus\Index($dir, $badSchema);
            $this->fail("a malformed regex analyzer was accepted");
        } catch (\ValueError $e) {
            // The caller's mistake (Issue #1730).
            $this->assertStringContainsString(
                "Failed to resolve analyzer for field 'body'",
                $e->getMessage()
            );
        }

        $this->assertFileExists($dir . "/README.txt", "unrelated pre-existing files must survive");
        $this->assertFileDoesNotExist($dir . "/schema.toml");
        $this->assertDirectoryDoesNotExist($dir . "/store");
    }

    // ── close() (Issue #1086/#1097) ────────────────────────────────────────
    //
    // Engine::build() (Issue #1086) takes an exclusive lock on the storage
    // directory, released only when the Engine is dropped. Without an
    // explicit close(), that release depends on PHP's refcounting GC
    // dropping the last reference, which is not guaranteed once an Index is
    // captured by a closure, stored in a container, or involved in a
    // reference cycle. close() makes the release deterministic.

    public function testCloseThenReopenSucceeds(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_indexdir_" . uniqid();
        mkdir($dir);
        $idx = new Laurus\Index($dir);
        $idx->close();

        $reopened = new Laurus\Index($dir);
        $this->assertNotNull($reopened);
    }

    public function testMethodAfterCloseThrows(): void
    {
        $idx = new Laurus\Index();
        $idx->close();

        $this->expectException(\Throwable::class);
        $idx->putDocument("doc1", ["title" => "hello"]);
    }

    public function testCloseIsIdempotent(): void
    {
        $idx = new Laurus\Index();
        $idx->close();
        $idx->close();
        $this->assertNotNull($idx);
    }

    // ── peek_commit_generation (Issue #1101) ──────────────────────────────
    //
    // Unlike Index::stats(), this is a namespaced global function, not tied
    // to any Index instance: it reads commit_generation.json directly from
    // disk without building an Engine at all, so it works even when no
    // Index for the given path has ever been constructed in this process --
    // the point being to let a caller cheaply decide whether opening (or
    // reopening) the index is worth doing at all.

    public function testPeekCommitGenerationRejectsANonIndexDirectory(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_peek_" . uniqid();
        mkdir($dir);

        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches('/not a laurus index directory/');
        Laurus\peek_commit_generation($dir);
    }

    public function testPeekCommitGenerationIsZeroBeforeAnyCommit(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_peek_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        new Laurus\Index($dir, $schema);

        $this->assertEquals(0, Laurus\peek_commit_generation($dir));
    }

    public function testPeekCommitGenerationAdvancesAfterACommit(): void
    {
        // Index::stats() doesn't expose a commitGeneration key yet in this
        // binding (that's currently laurus-python-only), so this only
        // checks the raw counter.
        $dir = sys_get_temp_dir() . "/laurus_peek_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $idx = new Laurus\Index($dir, $schema);
        $idx->putDocument("doc1", ["title" => "hello world"]);
        $idx->commit();

        $this->assertEquals(1, Laurus\peek_commit_generation($dir));
    }

    public function testPeekCommitGenerationSeesACommitMadeByAnotherHandle(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_peek_" . uniqid();
        mkdir($dir);
        $a = new Laurus\Index($dir);
        $a->putDocument("doc1", []);
        $a->commit();
        $a->close();

        $before = Laurus\peek_commit_generation($dir);

        $b = new Laurus\Index($dir);
        $b->putDocument("doc2", []);
        $b->commit();
        $b->close();

        $this->assertNotEquals($before, Laurus\peek_commit_generation($dir));
    }

    // ── Names reserved for built-in analyzers (Issue #1310) ───────────────

    // The entry tokenizes on whitespace without lowercasing, so a lowercase
    // query matches "Hello" only when the built-in `standard` analyzer is used.
    private const RESERVED_SCHEMA_TOML = <<<'TOML'
        [analyzers.standard]
        tokenizer = { type = "whitespace" }

        [fields.body.Text]
        analyzer = "standard"
        TOML;

    public function testAddAnalyzerRejectsReservedNames(): void
    {
        foreach (["standard", "keyword", "english", "simple", "noop"] as $name) {
            $schema = new Laurus\Schema();
            try {
                $schema->addAnalyzer($name, ["type" => "whitespace"]);
                $this->fail("addAnalyzer accepted reserved name '$name'");
            } catch (\ValueError $e) {
                $this->assertStringContainsString(
                    "Analyzer name '$name' is reserved for a built-in analyzer",
                    $e->getMessage()
                );
            }
            $this->assertSame([], $schema->analyzerNames());
        }
    }

    public function testAddAnalyzerAcceptsJapaneseName(): void
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer("japanese", ["type" => "whitespace"]);
        $this->assertSame(["japanese"], $schema->analyzerNames());
    }

    public function testInMemoryIndexRejectsReservedAnalyzerName(): void
    {
        $schema = Laurus\Schema::fromToml(self::RESERVED_SCHEMA_TOML);
        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches('/reserved for a built-in analyzer/');
        new Laurus\Index(null, $schema);
    }

    public function testPathIndexRejectsReservedAnalyzerNameAndWritesNothing(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_reserved_" . uniqid();
        $schema = Laurus\Schema::fromToml(self::RESERVED_SCHEMA_TOML);
        try {
            new Laurus\Index($dir, $schema);
            $this->fail("a reserved analyzer name was accepted");
        } catch (\ValueError $e) {
            $this->assertStringContainsString("reserved for a built-in analyzer", $e->getMessage());
        }
        $this->assertFalse(file_exists($dir), "a rejected create must write nothing");
    }

    public function testExistingIndexWithReservedAnalyzerNameStillOpens(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_reserved_" . uniqid();
        mkdir($dir);
        file_put_contents($dir . "/schema.toml", self::RESERVED_SCHEMA_TOML);
        $idx = new Laurus\Index($dir);
        $idx->putDocument("doc1", ["body" => "Hello World"]);
        $idx->commit();
        $this->assertCount(1, $idx->search("body:hello", 5)->getResults());
        $idx->close();
    }

    // ── Field names reserved for the engine (Issue #1329) ─────────────────

    private const RESERVED_FIELD_SCHEMA_TOML = <<<'TOML'
        default_fields = ["body"]

        [fields.body.Text]
        indexed = true
        stored = true

        [fields._secret.Text]
        indexed = true
        stored = true
        TOML;

    public function testInMemoryIndexRejectsReservedFieldName(): void
    {
        $schema = Laurus\Schema::fromToml(self::RESERVED_FIELD_SCHEMA_TOML);
        $this->expectException(\ValueError::class);
        $this->expectExceptionMessageMatches("/Field name '_secret' is reserved/");
        new Laurus\Index(null, $schema);
    }

    public function testPathIndexRejectsReservedFieldNameAndWritesNothing(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_reserved_field_" . uniqid();
        $schema = Laurus\Schema::fromToml(self::RESERVED_FIELD_SCHEMA_TOML);
        try {
            new Laurus\Index($dir, $schema);
            $this->fail("a reserved field name was accepted");
        } catch (\ValueError $e) {
            $this->assertStringContainsString("Field name '_secret' is reserved", $e->getMessage());
        }
        $this->assertFalse(file_exists($dir), "a rejected create must write nothing");
    }

    public function testExistingIndexWithReservedFieldNameStillOpens(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_reserved_field_" . uniqid();
        mkdir($dir);
        file_put_contents($dir . "/schema.toml", self::RESERVED_FIELD_SCHEMA_TOML);
        $idx = new Laurus\Index($dir);
        $idx->putDocument("doc1", ["body" => "Hello World"]);
        $idx->commit();
        $this->assertCount(1, $idx->search("body:hello", 5)->getResults());
        $idx->close();
    }

    // Issue #1331: every add*Field method rejects a reserved name at call
    // time and leaves the schema unchanged.
    public function testAddFieldMethodsRejectReservedName(): void
    {
        $adders = [
            "addTextField" => fn ($s) => $s->addTextField("_secret"),
            "addIntegerField" => fn ($s) => $s->addIntegerField("_secret"),
            "addFloatField" => fn ($s) => $s->addFloatField("_secret"),
            "addBooleanField" => fn ($s) => $s->addBooleanField("_secret"),
            "addDatetimeField" => fn ($s) => $s->addDatetimeField("_secret"),
            "addGeoField" => fn ($s) => $s->addGeoField("_secret"),
            "addGeo3dField" => fn ($s) => $s->addGeo3dField("_secret"),
            "addBytesField" => fn ($s) => $s->addBytesField("_secret"),
            "addHnswField" => fn ($s) => $s->addHnswField("_secret", 4),
            "addFlatField" => fn ($s) => $s->addFlatField("_secret", 4),
            "addIvfField" => fn ($s) => $s->addIvfField("_secret", 4),
            "addMultiVectorField" => fn ($s) => $s->addMultiVectorField("_secret", 4),
        ];
        foreach ($adders as $method => $add) {
            $schema = new Laurus\Schema();
            try {
                $add($schema);
                $this->fail("$method accepted reserved name '_secret'");
            } catch (\ValueError $e) {
                $this->assertStringContainsString(
                    "Field name '_secret' is reserved",
                    $e->getMessage()
                );
            }
            $this->assertSame([], $schema->fieldNames(), "$method must add nothing");
        }
    }

    // ── Field names holding `:` (Issue #2007) ─────────────────────────────

    private const COLON_FIELD_SCHEMA_TOML = <<<'TOML'
        [fields.a.Text]
        [fields."a:b".Text]
        TOML;

    private const COLON_FIELD_ERROR =
        "Field name 'a:b' is invalid: ':' separates a field from its terms in the index";

    public function testAddFieldMethodsRejectANameHoldingAColon(): void
    {
        $adders = [
            "addTextField" => fn ($s) => $s->addTextField("a:b"),
            "addIntegerField" => fn ($s) => $s->addIntegerField("a:b"),
            "addFloatField" => fn ($s) => $s->addFloatField("a:b"),
            "addBooleanField" => fn ($s) => $s->addBooleanField("a:b"),
            "addDatetimeField" => fn ($s) => $s->addDatetimeField("a:b"),
            "addGeoField" => fn ($s) => $s->addGeoField("a:b"),
            "addGeo3dField" => fn ($s) => $s->addGeo3dField("a:b"),
            "addBytesField" => fn ($s) => $s->addBytesField("a:b"),
            "addHnswField" => fn ($s) => $s->addHnswField("a:b", 4),
            "addFlatField" => fn ($s) => $s->addFlatField("a:b", 4),
            "addIvfField" => fn ($s) => $s->addIvfField("a:b", 4),
            "addMultiVectorField" => fn ($s) => $s->addMultiVectorField("a:b", 4),
        ];
        foreach ($adders as $method => $add) {
            $schema = new Laurus\Schema();
            $e = $this->thrownBy(fn () => $add($schema));
            $this->assertInstanceOf(\ValueError::class, $e, "$method must reject 'a:b'");
            $this->assertStringContainsString(self::COLON_FIELD_ERROR, $e->getMessage());
            $this->assertSame([], $schema->fieldNames(), "$method must add nothing");
        }
    }

    public function testInMemoryIndexRejectsAFieldNameHoldingAColon(): void
    {
        $schema = Laurus\Schema::fromToml(self::COLON_FIELD_SCHEMA_TOML);
        $e = $this->thrownBy(fn () => new Laurus\Index(null, $schema));
        $this->assertInstanceOf(\ValueError::class, $e);
        $this->assertStringContainsString(self::COLON_FIELD_ERROR, $e->getMessage());
        // Refused by the schema check, not by the engine's check on open.
        $this->assertStringNotContainsString("rebuild", $e->getMessage());
    }

    public function testPathIndexRejectsAFieldNameHoldingAColonAndWritesNothing(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_colon_field_" . uniqid();
        $schema = Laurus\Schema::fromToml(self::COLON_FIELD_SCHEMA_TOML);
        $e = $this->thrownBy(fn () => new Laurus\Index($dir, $schema));
        $this->assertInstanceOf(\ValueError::class, $e);
        $this->assertStringContainsString(self::COLON_FIELD_ERROR, $e->getMessage());
        $this->assertStringNotContainsString("rebuild", $e->getMessage());
        $this->assertFalse(file_exists($dir), "a rejected create must write nothing");
    }

    public function testExistingIndexWithAFieldNameHoldingAColonFailsToOpen(): void
    {
        $dir = sys_get_temp_dir() . "/laurus_colon_field_" . uniqid();
        mkdir($dir);
        file_put_contents($dir . "/schema.toml", self::COLON_FIELD_SCHEMA_TOML);
        $e = $this->thrownBy(fn () => new Laurus\Index($dir));
        $this->assertInstanceOf(\ValueError::class, $e);
        $this->assertMatchesRegularExpression("/'a:b'.*rebuild/", $e->getMessage());
    }

    // ── Late-interaction rescore (Issue #1351) ────────────────────────────
    //
    // Uses the same corpus as the Rust test
    // (`laurus/tests/late_interaction_rescore_test.rs`): against the query
    // token vectors [[1, 0], [0, 1]] the MaxSim scores are c 1.1, b 1.0,
    // d 0.9, a 0.1, e 0.05 — an order that matches neither the BM25 nor the
    // `vec` ranking — so the binding must rank exactly like the Rust API.

    private const RESCORE_QUERY = [[1.0, 0.0], [0.0, 1.0]];
    private const RESCORE_EXPECTED = ["c", "b", "d", "a", "e"];
    private const RESCORE_CORPUS = [
        "a" => ["rust", [1.0, 0.0], [[0.1, 0.0]]],
        "b" => ["rust rust", [0.9, 0.1], [[0.5, 0.5], [0.0, 0.2]]],
        "c" => ["rust language", [0.5, 0.5], [[0.9, 0.2]]],
        "d" => ["rust rust rust", [0.2, 0.8], [[0.3, 0.3], [0.6, 0.0]]],
        "e" => ["learning rust today", [0.0, 1.0], [[0.02, 0.03]]],
    ];

    private function createRescoreIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addFlatField("vec", 2);
        $schema->addMultiVectorField("tokens", 2, "dot_product");
        $idx = new Laurus\Index(null, $schema);
        foreach (self::RESCORE_CORPUS as $id => [$title, $vec, $tokens]) {
            $idx->putDocument($id, ["title" => $title, "vec" => $vec, "tokens" => $tokens]);
        }
        $idx->commit();
        return $idx;
    }

    private static function maxSim(array $query, array $tokens): float
    {
        $sum = 0.0;
        foreach ($query as $q) {
            $sum += max(array_map(
                fn ($t) => array_sum(array_map(fn ($a, $b) => $a * $b, $q, $t)),
                $tokens
            ));
        }
        return $sum;
    }

    private static function rankedIds(array $results): array
    {
        return array_map(fn ($r) => $r->getId(), $results);
    }

    private function rescore(?int $windowSize = null): Laurus\LateInteractionRescore
    {
        return new Laurus\LateInteractionRescore("tokens", self::RESCORE_QUERY, $windowSize);
    }

    public function testDslSearchIsReorderedByLateInteraction(): void
    {
        $idx = $this->createRescoreIndex();
        $this->assertNotSame(self::RESCORE_EXPECTED, self::rankedIds($idx->search("title:rust")->getResults()));

        $results = $idx->search("title:rust", 10, 0, null, $this->rescore())->getResults();

        $this->assertSame(self::RESCORE_EXPECTED, self::rankedIds($results));
        foreach ($results as $r) {
            $expected = self::maxSim(self::RESCORE_QUERY, self::RESCORE_CORPUS[$r->getId()][2]);
            $this->assertEqualsWithDelta($expected, $r->getScore(), 1e-5);
        }
    }

    public function testSearchRequestIsReorderedByLateInteraction(): void
    {
        $idx = $this->createRescoreIndex();
        $request = new Laurus\SearchRequest("title:rust", null, null, null, null, 10, 0, null, $this->rescore());
        $this->assertSame(self::RESCORE_EXPECTED, self::rankedIds($idx->search($request)->getResults()));

        $hybrid = new Laurus\SearchRequest(
            null, // query
            new Laurus\TermQuery("title", "rust"), // lexicalQuery
            new Laurus\VectorQuery("vec", [1.0, 0.0]), // vectorQuery
            null, // filterQuery
            new Laurus\RRF(), // fusion
            10, // limit
            0, // offset
            null, // highlight
            $this->rescore(), // rescore
        );
        $this->assertSame(self::RESCORE_EXPECTED, self::rankedIds($idx->search($hybrid)->getResults()));
    }

    public function testOnlyTheRescoreWindowIsReordered(): void
    {
        $idx = $this->createRescoreIndex();
        $baseline = $idx->search("title:rust")->getResults();
        $window = $this->rescore(1);
        $this->assertSame(1, $window->getWindowSize());

        $results = $idx->search("title:rust", 10, 0, null, $window)->getResults();

        $this->assertSame(self::rankedIds($baseline), self::rankedIds($results));
        $top = self::maxSim(self::RESCORE_QUERY, self::RESCORE_CORPUS[$results[0]->getId()][2]);
        $this->assertEqualsWithDelta($top, $results[0]->getScore(), 1e-5);
        for ($i = 1; $i < count($results); $i++) {
            $this->assertSame($baseline[$i]->getScore(), $results[$i]->getScore());
        }
    }

    public function testRescoreDefaultsAndString(): void
    {
        $this->assertSame(100, $this->rescore()->getWindowSize());
        $this->assertSame('LateInteractionRescore(field="tokens", window_size=100)', (string)$this->rescore());
    }

    /**
     * Issue #1384: the documented parameter names work as named arguments.
     */
    public function testLateInteractionRescoreAcceptsNamedArguments(): void
    {
        $rescore = new Laurus\LateInteractionRescore(field: "tokens", query: self::RESCORE_QUERY, windowSize: 1);
        $this->assertSame(1, $rescore->getWindowSize());
    }

    public function testTokenVectorsAreNotStored(): void
    {
        // Token vectors live only in the vector store, unlike a single vector.
        $doc = $this->createRescoreIndex()->getDocuments("b")[0];
        $this->assertArrayNotHasKey("tokens", $doc);
        $this->assertCount(2, $doc["vec"]);
    }

    public function testRescoreQueryMustBeTextOrTokenVectors(): void
    {
        foreach ([[1.0, 0.0], [[1.0], "x"], 42, null] as $query) {
            try {
                new Laurus\LateInteractionRescore("tokens", $query);
                $this->fail("accepted " . json_encode($query));
            } catch (\TypeError $e) {
                $this->assertStringContainsString("query must be a string or a list of numeric lists", $e->getMessage());
            }
        }
        // A non-numeric element is a wrong type: \TypeError, as the other
        // cases above (Issue #1630; it was an \Exception).
        $this->expectException(\TypeError::class);
        $this->expectExceptionMessage("token vector 0 must hold only numbers");
        new Laurus\LateInteractionRescore("tokens", [[1.0, "x"]]);
    }

    public function testRescoreMustBeALateInteractionRescore(): void
    {
        $this->expectException(\TypeError::class);
        $this->expectExceptionMessage("rescore must be a Laurus\\LateInteractionRescore");
        $this->createRescoreIndex()->search("title:rust", 10, 0, null, new Laurus\RRF());
    }

    public function testInvalidRescoreIsRejected(): void
    {
        $idx = $this->createRescoreIndex();
        $cases = [
            "has no token-level embedder" => new Laurus\LateInteractionRescore("tokens", "rust"),
            "needs a MultiVector field" => new Laurus\LateInteractionRescore("vec", self::RESCORE_QUERY),
            "between 1 and 1024 query vectors" => new Laurus\LateInteractionRescore("tokens", []),
            "has dimension 3" => new Laurus\LateInteractionRescore("tokens", [[1.0, 0.0, 0.0]]),
            "window_size" => $this->rescore(0),
        ];
        foreach ($cases as $message => $rescore) {
            try {
                $idx->search("title:rust", 10, 0, null, $rescore);
                $this->fail("accepted a rescore that should fail with '$message'");
            } catch (\ValueError $e) {
                $this->assertStringContainsString($message, $e->getMessage());
            }
        }
    }

    public function testInvalidTokenVectorsAreRejected(): void
    {
        $idx = $this->createRescoreIndex();
        try {
            $idx->putDocument("x", ["title" => "rust", "tokens" => [[1.0, 0.0], [0.0]]]);
            $this->fail("accepted ragged token vectors");
        } catch (\ValueError $e) {
            $this->assertStringContainsString("tokens", $e->getMessage());
        }
        foreach ([[[1.0, true]], [[1.0, "x"]]] as $tokens) {
            try {
                $idx->putDocument("x", ["title" => "rust", "tokens" => $tokens]);
                $this->fail("accepted " . json_encode($tokens));
            } catch (\TypeError $e) {
                // Issue #1630: a wrong type is a \TypeError (it was an \Exception).
                $this->assertStringContainsString("token vector 0 must hold only numbers", $e->getMessage());
            }
        }
    }

    public function testIntegerTokenVectorsAreAccepted(): void
    {
        $idx = $this->createRescoreIndex();
        $idx->putDocument("x", ["title" => "rust", "tokens" => [[2, 0]]]);
        $idx->commit();
        $results = $idx->search("title:rust", 10, 0, null, $this->rescore())->getResults();
        $this->assertSame("x", $results[0]->getId());
        $this->assertEqualsWithDelta(2.0, $results[0]->getScore(), 1e-5);
    }

    public function testAddMultiVectorFieldRejectsInvalidOptions(): void
    {
        $cases = [
            [[0], "dimension must be greater than 0"],
            [[-1], "dimension must be greater than 0"],
            [[2, "euclidean"], "distance must be Cosine or DotProduct"],
            [[2, "dot_product", null, "binary"], "requires distance Cosine"],
            [[2, null, null, null, 0], "pool_factor must be at least 1"],
            [[2, null, null, null, -2], "pool_factor must be at least 1"],
        ];
        foreach ($cases as [$args, $message]) {
            $schema = new Laurus\Schema();
            try {
                $schema->addMultiVectorField("tokens", ...$args);
                $this->fail("accepted invalid options: " . json_encode($args));
            } catch (\ValueError $e) {
                $this->assertStringContainsString($message, $e->getMessage());
            }
            $this->assertSame([], $schema->fieldNames());
        }
    }

    public function testAddMultiVectorFieldAcceptsStorageOption(): void
    {
        foreach (["int8", "binary"] as $storage) {
            $schema = new Laurus\Schema();
            $schema->addMultiVectorField("tokens", 2, "cosine", null, $storage);
            $this->assertSame(["tokens"], $schema->fieldNames());
        }
    }

    public function testAddMultiVectorFieldAcceptsPoolFactor(): void
    {
        $schema = new Laurus\Schema();
        $schema->addMultiVectorField("tokens", 2, "cosine", null, null, 2);
        $this->assertSame(["tokens"], $schema->fieldNames());
    }

    public function testUnknownMultiVectorStorageRejected(): void
    {
        $schema = new Laurus\Schema();
        $this->expectException(\Throwable::class);
        $schema->addMultiVectorField("tokens", 2, "cosine", null, "bogus");
    }

    public function testAddEmbedderAcceptsEveryCoreType(): void
    {
        $schema = new Laurus\Schema();
        $schema->addEmbedder("colbert", [
            "type" => "candle_colbert",
            "model" => "colbert-ir/colbertv2.0",
            "revision" => "main",
            "query_maxlen" => 16,
            "doc_maxlen" => 64,
        ]);
        $schema->addMultiVectorField("tokens", 128, null, "colbert");

        $toml = Laurus\Schema::fromToml($schema->toToml())->toToml();
        $this->assertStringContainsString('type = "candle_colbert"', $toml);
        $this->assertStringContainsString("query_maxlen = 16", $toml);
        $this->assertStringContainsString('embedder = "colbert"', $toml);
    }

    public function testAddEmbedderRejectsInvalidConfig(): void
    {
        $cases = [
            "missing field `model`" => ["type" => "candle_bert"],
            "unknown variant" => ["type" => "nope"],
            "missing field `type`" => ["model" => "x"],
        ];
        foreach ($cases as $message => $config) {
            // Checked outside the `try`: `fail()` throws an exception, too,
            // and its message would contain `$message`, so a config that was
            // accepted would pass a check inside the `catch`.
            $error = null;
            try {
                (new Laurus\Schema())->addEmbedder("e", $config);
            } catch (\Exception $e) {
                $error = $e->getMessage();
            }
            $this->assertNotNull($error, "accepted an invalid embedder config: $message");
            $this->assertStringContainsString($message, $error);
        }
    }

    /**
     * Issue #1700: an unknown key in an analyzer component (also one that
     * takes no parameters), an embedder config or a TOML schema is an error
     * naming the key, not a setting that silently keeps its default.
     */
    public function testUnknownKeysAreRejected(): void
    {
        $whitespace = ["type" => "whitespace"];
        $cases = [
            "invalid tokenizer: unknown field `gap`" => fn () => (new Laurus\Schema())
                ->addAnalyzer("a", ["type" => "regex", "gap" => true]),
            "invalid tokenizer: unknown field `pattern`" => fn () => (new Laurus\Schema())
                ->addAnalyzer("a", ["type" => "whitespace", "pattern" => "x"]),
            "invalid charFilters[0]: unknown field `from`" => fn () => (new Laurus\Schema())
                ->addAnalyzer("a", $whitespace, [["type" => "unicode_normalization", "form" => "nfkc", "from" => "x"]]),
            "invalid tokenFilters[0]: unknown field `words`" => fn () => (new Laurus\Schema())
                ->addAnalyzer("a", $whitespace, null, [["type" => "lowercase", "words" => ["the"]]]),
            "unknown field `model`" => fn () => (new Laurus\Schema())
                ->addEmbedder("e", ["type" => "precomputed", "model" => "x"]),
            "unknown field `modle`" => fn () => (new Laurus\Schema())
                ->addEmbedder("e", ["type" => "candle_bert", "model" => "m", "modle" => "x"]),
            "unknown field `indexd`" => fn () => Laurus\Schema::fromToml("[fields.body.Text]\nindexd = false\n"),
        ];
        foreach ($cases as $message => $call) {
            // Checked outside the `try`, since `fail()` throws an exception
            // whose message would contain `$message`; `fromToml` throws a
            // `ValueError`, which is not an `\Exception`.
            $error = null;
            try {
                $call();
            } catch (\Throwable $e) {
                $error = $e->getMessage();
            }
            $this->assertNotNull($error, "accepted an unknown key: $message");
            $this->assertStringContainsString($message, $error);
        }
    }

    // ── Result grouping (Issue #1297) ─────────────────────────────────────
    //
    // Uses the corpus of `laurus-server/tests/grpc_group_by_test.rs`: three
    // documents added as chunks sharing their `_id`, with Flat vectors so the
    // vector ranking against [1, 0] — and with it the groups — is exact.

    private const GROUP_CHUNKS = [
        ["a", "rust rust rust guide", [1.0, 0.0]],
        ["a", "rust rust intro", [0.9, 0.1]],
        ["a", "rust appendix notes", [0.3, 0.7]],
        ["b", "rust rust book chapter", [0.8, 0.2]],
        ["b", "rust history of programming", [0.2, 0.8]],
        ["c", "rust", [0.6, 0.4]],
    ];

    /** Each group as [id, titles of its hits, best first] with groupSize 2. */
    private const GROUP_EXPECTED = [
        ["a", ["rust rust rust guide", "rust rust intro"]],
        ["b", ["rust rust book chapter", "rust history of programming"]],
        ["c", ["rust"]],
    ];

    private function createGroupIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("title");
        $schema->addFlatField("vec", 2);
        $idx = new Laurus\Index(null, $schema);
        foreach (self::GROUP_CHUNKS as [$id, $title, $vec]) {
            $idx->addDocument($id, ["title" => $title, "vec" => $vec]);
        }
        $idx->commit();
        return $idx;
    }

    private static function groupVectorQuery(): Laurus\VectorQuery
    {
        return new Laurus\VectorQuery("vec", [1.0, 0.0]);
    }

    private function groupsOf(array $results): array
    {
        $groups = [];
        foreach ($results as $r) {
            $this->assertSame($r->getId(), $r->getGroupKey());
            foreach ($r->getInnerHits() as $hit) {
                $this->assertSame($r->getGroupKey(), $hit->getGroupKey());
                $this->assertSame([], $hit->getInnerHits());
            }
            $titles = array_map(fn ($h) => $h->getDocument()["title"], [$r, ...$r->getInnerHits()]);
            $groups[] = [$r->getId(), $titles];
        }
        return $groups;
    }

    public function testSearchGroupsChunksById(): void
    {
        $idx = $this->createGroupIndex();
        $results = $idx->search(self::groupVectorQuery(), groupBy: new Laurus\GroupBy("_id", groupSize: 2))->getResults();
        $this->assertSame(self::GROUP_EXPECTED, $this->groupsOf($results));

        $oneEach = $idx->search(self::groupVectorQuery(), groupBy: new Laurus\GroupBy("_id"))->getResults();
        $this->assertSame(["a", "b", "c"], self::rankedIds($oneEach));
        foreach ($oneEach as $r) {
            $this->assertSame([], $r->getInnerHits());
        }
    }

    public function testUngroupedResultsHaveNoGroup(): void
    {
        $results = $this->createGroupIndex()->search(self::groupVectorQuery())->getResults();
        $this->assertCount(count(self::GROUP_CHUNKS), $results);
        foreach ($results as $r) {
            $this->assertNull($r->getGroupKey());
            $this->assertSame([], $r->getInnerHits());
        }
    }

    public function testSearchRequestCarriesItsOwnGroupBy(): void
    {
        $request = new Laurus\SearchRequest(
            null, // query
            null, // lexicalQuery
            self::groupVectorQuery(), // vectorQuery
            null, // filterQuery
            null, // fusion
            10, // limit
            0, // offset
            null, // highlight
            null, // rescore
            new Laurus\GroupBy("_id", groupSize: 2), // groupBy
        );
        $this->assertSame(self::GROUP_EXPECTED, $this->groupsOf($this->createGroupIndex()->search($request)->getResults()));
    }

    public function testSearchBatchGroupsEveryQuery(): void
    {
        $batch = $this->createGroupIndex()->searchBatch(
            [self::groupVectorQuery(), self::groupVectorQuery()],
            groupBy: new Laurus\GroupBy("_id", groupSize: 2),
        );
        $this->assertSame(
            [self::GROUP_EXPECTED, self::GROUP_EXPECTED],
            array_map(fn ($response) => $this->groupsOf($response->getResults()), $batch)
        );
    }

    public function testGroupByAccessorsAndString(): void
    {
        $groupBy = new Laurus\GroupBy(field: "parent", groupSize: 3);
        $this->assertSame(["parent", 3], [$groupBy->getField(), $groupBy->getGroupSize()]);
        $this->assertSame('GroupBy(field="parent", group_size=3)', (string)$groupBy);
        $this->assertSame(1, (new Laurus\GroupBy("parent"))->getGroupSize());
    }

    public function testGroupByMustBeAGroupBy(): void
    {
        $this->expectException(\TypeError::class);
        $this->expectExceptionMessage("groupBy must be a Laurus\\GroupBy");
        $this->createGroupIndex()->search(self::groupVectorQuery(), groupBy: "_id");
    }

    public function testInvalidGroupByIsRejected(): void
    {
        $idx = $this->createGroupIndex();
        $cases = [
            new Laurus\GroupBy("missing"),
            new Laurus\GroupBy("vec"),
            new Laurus\GroupBy("_id", groupSize: 0),
        ];
        foreach ($cases as $groupBy) {
            try {
                $idx->search(self::groupVectorQuery(), groupBy: $groupBy);
                $this->fail("accepted an invalid grouping: $groupBy");
            } catch (\ValueError $e) {
                $this->assertStringContainsString("group_by", $e->getMessage());
            }
        }
    }

    // ── Sorting and distances (Issue #2143) ──────────────────────────────

    private const SORT_CENTER = ["lat" => 10.0, "lon" => 30.0];
    private const SORT_ORIGIN = ["x" => 0.0, "y" => 0.0, "z" => 0.0];

    /**
     * The kind, the year, how many degrees north of the center each point is,
     * the position (5, 50, 300 or 2,000 m from the origin) and the vector of
     * each place. They are in none of the orders the tests expect. "twin" has
     * two points, and "nowhere" has none.
     */
    private const SORT_PLACES = [
        "far" => ["cafe", 2002, [0.1], [0.0, 0.0, 300.0], [1.0, 0.0]],
        "near" => ["cafe", 2003, [0.001], [3.0, 4.0, 0.0], [0.0, 1.0]],
        "nowhere" => ["cafe", 2000, null, null, [0.9, 0.1]],
        "twin" => ["cafe", 2004, [1.0, 0.05], [2000.0, 0.0, 0.0], [0.5, 0.5]],
        "mid" => ["cafe", 2001, [0.01], [0.0, 30.0, 40.0], [0.6, 0.4]],
        "bar" => ["bar", 1999, [0.0], [0.0, 0.0, 0.0], [0.1, 0.9]],
    ];

    /** How many degrees from the center each cafe is, the nearest first. */
    private const SORT_DEGREES = ["near" => 0.001, "mid" => 0.01, "twin" => 0.05, "far" => 0.1, "nowhere" => null];
    private const SORT_POSITIONS = ["near" => 5.0, "mid" => 50.0, "far" => 300.0, "twin" => 2000.0, "nowhere" => null];
    private const SORT_FARTHEST_FIRST = ["far", "twin", "mid", "near", "nowhere"];
    private const SORT_BY_YEAR = ["nowhere", "mid", "far", "near", "twin"];

    private function createSortIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("kind");
        $schema->addIntegerField("year");
        $schema->addGeoField("location", multiValued: true);
        $schema->addGeoField("unstored", stored: false);
        $schema->addGeo3dField("position");
        $schema->addFlatField("vec", 2);
        $idx = new Laurus\Index(null, $schema);
        foreach (self::SORT_PLACES as $id => [$kind, $year, $degrees, $position, $vec]) {
            $doc = ["kind" => $kind, "year" => $year, "vec" => $vec];
            if ($degrees !== null) {
                $doc["location"] = array_map(fn ($d) => ["lat" => 10.0 + $d, "lon" => 30.0], $degrees);
                $doc["unstored"] = $doc["location"][0];
                $doc["position"] = array_combine(["x", "y", "z"], $position);
            }
            $idx->putDocument($id, $doc);
            // Two segments, so that the order is merged from both.
            if ($id === "nowhere") {
                $idx->commit();
            }
        }
        $idx->commit();
        return $idx;
    }

    private function nearCenter(?string $order = null): Laurus\SortBy
    {
        return new Laurus\SortBy("location", $order, self::SORT_CENTER);
    }

    private function fromCenter(): Laurus\DistanceFrom
    {
        return new Laurus\DistanceFrom("location", self::SORT_CENTER);
    }

    /**
     * The distances from the center of the places `$ids`, in this order.
     *
     * @return array<string, ?float>
     */
    private static function sortDistances(array $ids): array
    {
        return array_combine($ids, array_map(function ($id) {
            $degrees = self::SORT_DEGREES[$id];
            return $degrees === null ? null : 6371000.0 * deg2rad($degrees);
        }, $ids));
    }

    /** @return array<string, ?float> */
    private static function sortPositions(array $ids): array
    {
        return array_combine($ids, array_map(fn ($id) => self::SORT_POSITIONS[$id], $ids));
    }

    /** The results are `$expected`, ids with their distances, in this order. */
    private function assertDistances(array $expected, array $results): void
    {
        $this->assertSame(array_keys($expected), array_map(fn ($r) => $r->getId(), $results));
        foreach ($results as $result) {
            $distance = $expected[$result->getId()];
            if ($distance === null) {
                $this->assertNull($result->getDistance());
            } else {
                $this->assertEqualsWithDelta($distance, $result->getDistance(), 1e-6);
            }
        }
    }

    public function testSortByDistanceOrdersTheResults(): void
    {
        $idx = $this->createSortIndex();
        $nearest = array_keys(self::SORT_DEGREES);
        $this->assertDistances(
            self::sortDistances($nearest),
            $idx->search("kind:cafe", sortBy: $this->nearCenter())->getResults()
        );
        // "twin" counts with its closest point, and "nowhere" is still last.
        $this->assertDistances(
            self::sortDistances(self::SORT_FARTHEST_FIRST),
            $idx->search("kind:cafe", sortBy: $this->nearCenter("desc"))->getResults()
        );
        $this->assertDistances(
            self::sortDistances(["mid", "twin"]),
            $idx->search("kind:cafe", 2, 1, sortBy: $this->nearCenter())->getResults()
        );
        // A Geo3d field is measured in a straight line.
        $this->assertDistances(
            self::SORT_POSITIONS,
            $idx->search(
                "kind:cafe",
                sortBy: new Laurus\SortBy("position", center: self::SORT_ORIGIN)
            )->getResults()
        );
    }

    public function testSortByOrdersTheResultsByAField(): void
    {
        $idx = $this->createSortIndex();
        foreach ([
            [null, self::SORT_BY_YEAR],
            ["ASC", self::SORT_BY_YEAR],
            ["desc", array_reverse(self::SORT_BY_YEAR)],
        ] as [$order, $expected]) {
            $results = $idx->search("kind:cafe", sortBy: new Laurus\SortBy("year", $order, null))->getResults();
            $this->assertDistances(array_fill_keys($expected, null), $results);
        }
    }

    public function testDistanceDoesNotOrderTheResults(): void
    {
        $idx = $this->createSortIndex();
        $plain = $idx->search("kind:cafe", sortBy: null, distance: null)->getResults();
        $order = array_map(fn ($r) => $r->getId(), $plain);
        $this->assertNotSame(array_keys(self::SORT_DEGREES), $order);
        $this->assertDistances(array_fill_keys($order, null), $plain);
        $this->assertDistances(
            self::sortDistances($order),
            $idx->search("kind:cafe", distance: $this->fromCenter())->getResults()
        );
        // Beside a vector query, and in the hits of a group.
        $vector = new Laurus\VectorQuery("vec", [1.0, 0.0]);
        $this->assertDistances(
            self::sortDistances(["far", "nowhere", "mid"]),
            $idx->search($vector, 3, distance: $this->fromCenter())->getResults()
        );
        $groups = $idx->search(
            "kind:cafe",
            groupBy: new Laurus\GroupBy("kind", groupSize: 5),
            distance: $this->fromCenter()
        )->getResults();
        $this->assertCount(1, $groups);
        $hits = [$groups[0], ...$groups[0]->getInnerHits()];
        $ids = array_map(fn ($r) => $r->getId(), $hits);
        $this->assertEqualsCanonicalizing(array_keys(self::SORT_DEGREES), $ids);
        $this->assertDistances(self::sortDistances($ids), $hits);
    }

    public function testSearchRequestAndSearchBatchTakeASortByAndADistance(): void
    {
        $idx = $this->createSortIndex();
        $fromOrigin = new Laurus\DistanceFrom("position", self::SORT_ORIGIN);
        // The distance asked for wins over the one from the sort's center.
        $expected = self::sortPositions(self::SORT_FARTHEST_FIRST);
        $this->assertDistances(
            $expected,
            $idx->search("kind:cafe", sortBy: $this->nearCenter("desc"), distance: $fromOrigin)->getResults()
        );
        $request = new Laurus\SearchRequest(
            lexicalQuery: new Laurus\TermQuery("kind", "cafe"),
            sortBy: $this->nearCenter("desc"),
            distance: $fromOrigin,
        );
        $this->assertDistances($expected, $idx->search($request)->getResults());

        // The request in the batch keeps its own.
        $batch = $idx->searchBatch(
            ["kind:cafe", $request],
            sortBy: new Laurus\SortBy("year"),
            distance: $this->fromCenter()
        );
        $this->assertDistances(self::sortDistances(self::SORT_BY_YEAR), $batch[0]->getResults());
        $this->assertDistances($expected, $batch[1]->getResults());
    }

    public function testSortByAndDistanceFromAccessorsAndString(): void
    {
        $sortBy = new Laurus\SortBy(field: "location", order: "DESC", center: self::SORT_CENTER);
        $this->assertSame(
            ["location", "desc", self::SORT_CENTER],
            [$sortBy->getField(), $sortBy->getOrder(), $sortBy->getCenter()]
        );
        $this->assertSame("SortBy(field='location', order='desc', center=[lat=10, lon=30])", (string) $sortBy);
        $byYear = new Laurus\SortBy("year");
        $this->assertSame(["asc", null], [$byYear->getOrder(), $byYear->getCenter()]);
        $this->assertSame("SortBy(field='year', order='asc', center=null)", (string) $byYear);

        $distance = new Laurus\DistanceFrom("position", self::SORT_ORIGIN);
        $this->assertSame(["position", self::SORT_ORIGIN], [$distance->getField(), $distance->getCenter()]);
        $this->assertSame("DistanceFrom(field='position', center=[x=0, y=0, z=0])", (string) $distance);
    }

    public function testSortByAndDistanceFromRejectAValueTheyCannotRead(): void
    {
        $shape = "center must be an array with the keys 'lat' and 'lon' for a Geo field";
        foreach ([
            [[10.0, 30.0], \TypeError::class, $shape],
            ["tokyo", \TypeError::class, $shape],
            [new \stdClass(), \TypeError::class, $shape],
            [["lat" => 10.0], \TypeError::class, $shape],
            [["lat" => 95.0, "lon" => 0.0], \ValueError::class, "latitude: 95"],
            [["lat" => "x", "lon" => 0.0], \TypeError::class, "center: 'lat' must be a float"],
        ] as [$center, $class, $message]) {
            foreach ([
                fn () => new Laurus\SortBy("location", center: $center),
                fn () => new Laurus\DistanceFrom("location", $center),
            ] as $build) {
                $thrown = $this->thrownBy($build);
                $this->assertInstanceOf($class, $thrown, $message);
                $this->assertStringContainsString($message, $thrown->getMessage());
            }
        }
        // A null center is the same as none for a sort, which is then by value.
        $thrown = $this->thrownBy(fn () => new Laurus\DistanceFrom("location", null));
        $this->assertInstanceOf(\TypeError::class, $thrown);
        $this->assertStringContainsString($shape, $thrown->getMessage());
        $thrown = $this->thrownBy(fn () => new Laurus\SortBy("year", "down"));
        $this->assertInstanceOf(\ValueError::class, $thrown);
        $this->assertStringContainsString('unknown sort order "down"', $thrown->getMessage());
    }

    public function testSortByAndDistanceMustBeTheirClasses(): void
    {
        $idx = $this->createSortIndex();
        foreach ([
            "search" => fn (...$args) => $idx->search("kind:cafe", ...$args),
            "searchBatch" => fn (...$args) => $idx->searchBatch([], ...$args),
            "SearchRequest" => fn (...$args) => new Laurus\SearchRequest(...$args),
        ] as $name => $call) {
            $thrown = $this->thrownBy(fn () => $call(sortBy: "year"));
            $this->assertInstanceOf(\TypeError::class, $thrown, $name);
            $this->assertSame("sortBy must be a Laurus\\SortBy", $thrown->getMessage());
            $thrown = $this->thrownBy(fn () => $call(distance: $this->nearCenter()));
            $this->assertInstanceOf(\TypeError::class, $thrown, $name);
            $this->assertSame("distance must be a Laurus\\DistanceFrom", $thrown->getMessage());
        }
    }

    public function testTheEngineRefusesASortByOrADistanceItCannotUse(): void
    {
        $idx = $this->createSortIndex();
        $vector = new Laurus\VectorQuery("vec", [1.0, 0.0]);
        foreach ([
            ["unknown field 'yaer'", "kind:cafe", ["sortBy" => new Laurus\SortBy("yaer")]],
            ["give a center", "kind:cafe", ["sortBy" => new Laurus\SortBy("location")]],
            ["is not stored", "kind:cafe",
                ["sortBy" => new Laurus\SortBy("unstored", center: self::SORT_CENTER)]],
            ["is a Geo3d field", "kind:cafe",
                ["sortBy" => new Laurus\SortBy("position", center: self::SORT_CENTER)]],
            ["holds no points", "kind:cafe",
                ["distance" => new Laurus\DistanceFrom("year", self::SORT_CENTER)]],
            ["is a Geo field", "kind:cafe",
                ["distance" => new Laurus\DistanceFrom("location", self::SORT_ORIGIN)]],
            ["cannot be combined with a vector query", $vector, ["sortBy" => $this->nearCenter()]],
        ] as [$message, $query, $args]) {
            $thrown = $this->thrownBy(fn () => $idx->search($query, ...$args));
            $this->assertInstanceOf(\ValueError::class, $thrown, $message);
            $this->assertStringContainsString($message, $thrown->getMessage());
        }
    }

    // ── Parameter names (Issue #1694) ────────────────────────────────────

    /**
     * Every parameter of the extension is named in camelCase, as the methods
     * of PHP's own classes name theirs (`SplFixedArray::fromArray($preserveKeys)`),
     * so that a named argument is spelled one way across the binding
     * (Issue #1694).
     */
    public function testEveryParameterNameIsCamelCase(): void
    {
        $ext = new \ReflectionExtension("laurus-php");
        $functions = [];
        foreach ($ext->getClasses() as $class) {
            foreach ($class->getMethods() as $method) {
                if ($method->getDeclaringClass()->getName() === $class->getName()) {
                    $functions[$class->getName() . "::" . $method->getName()] = $method;
                }
            }
        }
        foreach ($ext->getFunctions() as $name => $function) {
            $functions[$name] = $function;
        }
        $checked = 0;
        $wrong = [];
        foreach ($functions as $where => $function) {
            foreach ($function->getParameters() as $p) {
                $checked++;
                if (preg_match('/^[a-z][a-zA-Z0-9]*$/', $p->getName()) !== 1) {
                    $wrong[] = "$where(\$" . $p->getName() . ")";
                }
            }
        }
        $this->assertGreaterThan(100, $checked, "too few parameters found in the extension");
        $this->assertSame([], $wrong, implode("\n", $wrong));
    }

    /**
     * The renamed parameters are taken by name, and their old snake_case
     * names are not, since PHP has no alias for a parameter name. The
     * strings that name a parameter use the new names (Issue #1694).
     */
    public function testRenamedParametersAreTakenByName(): void
    {
        $schema = new Laurus\Schema();
        $schema->addHnswField("v", 8, efConstruction: 123, defaultEfSearch: 45);
        $schema->addIvfField("i", 8, nClusters: 12, nProbe: 3);
        $schema->addTextField("t", multiValued: true, positionIncrementGap: 7);
        $toml = $schema->toToml();
        foreach ([
            "ef_construction = 123",
            "default_ef_search = 45",
            "n_clusters = 12",
            "n_probe = 3",
            "multi_valued = true",
            "position_increment_gap = 7",
        ] as $line) {
            $this->assertStringContainsString($line, $toml);
        }

        $this->assertSame(
            "WalSyncPolicy.group(maxRecords=7, maxBytes=4096, maxIntervalMs=5)",
            (string) Laurus\WalSyncPolicy::group(maxRecords: 7, maxBytes: 4096, maxIntervalMs: 5)
        );
        $this->assertSame(
            "GeoDistanceQuery.withinRadius(field='loc', lat=35.5, lon=139.25, distanceM=1000)",
            (string) Laurus\GeoDistanceQuery::withinRadius("loc", 35.5, 139.25, distanceM: 1000.0)
        );

        $caught = null;
        try {
            (new Laurus\Schema())->addHnswField("v", 8, ef_construction: 123);
        } catch (\Throwable $e) {
            $caught = $e;
        }
        $this->assertInstanceOf(\Error::class, $caught);
        $this->assertSame('Unknown named parameter $ef_construction', $caught->getMessage());
    }

    // ── Total hits (Issue #1472) ─────────────────────────────────────────
    //
    // `search`, `searchBatch` and `new SearchRequest(...)` take
    // `$trackTotalHits`, read as the HTTP gateway reads
    // `"track_total_hits"`: an int counts exactly up to it, `true` counts
    // every match, and `false` or `null` counts nothing. Each search returns
    // a `Laurus\SearchResponse` whose `getTotalHits()` holds the count and
    // whether it is exact (`"eq"`) or a lower bound (`"gte"`).

    /**
     * Return an index where five documents match `body:rust` and one
     * matches `body:python`.
     */
    private function createTotalHitsIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("body");
        $idx = new Laurus\Index(null, $schema);
        for ($i = 0; $i < 5; $i++) {
            $idx->putDocument("rust$i", ["body" => "rust $i"]);
        }
        $idx->putDocument("python", ["body" => "python"]);
        $idx->commit();
        return $idx;
    }

    /**
     * The total of a response as `[value, relation]`, or null.
     */
    private function totalOf(Laurus\SearchResponse $response): ?array
    {
        $total = $response->getTotalHits();
        return $total === null ? null : [$total->getValue(), $total->getRelation()];
    }

    /**
     * The exception `$call` throws, or null.
     */
    private function thrownBy(callable $call): ?\Throwable
    {
        try {
            $call();
        } catch (\Throwable $e) {
            return $e;
        }
        return null;
    }

    public function testSearchCountsTheMatchesAsAsked(): void
    {
        $idx = $this->createTotalHitsIndex();
        $cases = [
            "above" => [1000, [5, "eq"]],
            "below" => [3, [3, "gte"]],
            "true" => [true, [5, "eq"]],
            "false" => [false, null],
            "null" => [null, null],
        ];
        foreach ($cases as $label => [$track, $expected]) {
            $response = $idx->search("body:rust", 2, trackTotalHits: $track);
            $this->assertInstanceOf(Laurus\SearchResponse::class, $response, $label);
            $this->assertCount(2, $response->getResults(), $label);
            $this->assertSame($expected, $this->totalOf($response), $label);
        }
    }

    public function testSearchCountsNothingByDefault(): void
    {
        $response = $this->createTotalHitsIndex()->search("body:rust", 2);
        $this->assertCount(2, $response->getResults());
        $this->assertNull($response->getTotalHits());
    }

    public function testSearchTakesTrackTotalHitsAsTheLastPositionalArgument(): void
    {
        $response = $this->createTotalHitsIndex()->search("body:rust", 2, 0, null, null, null, 3);
        $this->assertSame([3, "gte"], $this->totalOf($response));
    }

    public function testSearchRejectsZeroThroughTheEngine(): void
    {
        $idx = $this->createTotalHitsIndex();
        $caught = $this->thrownBy(fn () => $idx->search("body:rust", trackTotalHits: 0));
        $this->assertInstanceOf(\ValueError::class, $caught);
        $this->assertStringContainsString("track_total_hits must count at least 1 match", $caught->getMessage());
    }

    public function testSearchRejectsANegativeTrackTotalHits(): void
    {
        $idx = $this->createTotalHitsIndex();
        $caught = $this->thrownBy(fn () => $idx->search("body:rust", trackTotalHits: -1));
        $this->assertInstanceOf(\ValueError::class, $caught);
        $this->assertSame("Index::search: trackTotalHits must be at least 0, got -1", $caught->getMessage());
    }

    public function testSearchRejectsATrackTotalHitsOfAnotherType(): void
    {
        $idx = $this->createTotalHitsIndex();
        // PHP's type juggling would read "1000" and 1.5 as numbers; they are
        // not ints here.
        foreach (["string" => "1000", "float" => 1.5, "array" => ["upTo" => 3]] as $label => $value) {
            $caught = $this->thrownBy(fn () => $idx->search("body:rust", trackTotalHits: $value));
            $this->assertInstanceOf(\TypeError::class, $caught, $label);
            $this->assertStringStartsWith(
                "Index::search: trackTotalHits must be true, false, null or an int from 0 up, got a value of type ",
                $caught->getMessage(),
                $label
            );
        }
    }

    public function testSearchRequestCarriesItsOwnTrackTotalHits(): void
    {
        $idx = $this->createTotalHitsIndex();
        $request = new Laurus\SearchRequest(query: "body:rust", limit: 2, trackTotalHits: 3);
        $this->assertSame([3, "gte"], $this->totalOf($idx->search($request)));

        // A SearchRequest uses its own value, as it does its own limit.
        $plain = new Laurus\SearchRequest(query: "body:rust", limit: 2);
        $this->assertNull($this->totalOf($idx->search($plain, trackTotalHits: true)));
    }

    public function testSearchRequestRejectsATrackTotalHitsOfAnotherType(): void
    {
        $caught = $this->thrownBy(
            fn () => new Laurus\SearchRequest(query: "body:rust", trackTotalHits: "1000")
        );
        $this->assertInstanceOf(\TypeError::class, $caught);
        $this->assertStringStartsWith("SearchRequest: trackTotalHits must be true, false, null", $caught->getMessage());
    }

    public function testSearchBatchReturnsEachQuerysTotal(): void
    {
        $idx = $this->createTotalHitsIndex();
        $responses = $idx->searchBatch(["body:rust", "body:python", "body:missing"], 2, trackTotalHits: 1000);
        $this->assertSame(
            [[5, "eq"], [1, "eq"], [0, "eq"]],
            array_map(fn ($r) => $this->totalOf($r), $responses)
        );
        $this->assertSame([2, 1, 0], array_map(fn ($r) => count($r->getResults()), $responses));
    }

    public function testSearchBatchLetsASearchRequestUseItsOwnValue(): void
    {
        $idx = $this->createTotalHitsIndex();
        $request = new Laurus\SearchRequest(query: "body:rust", limit: 2, trackTotalHits: 3);
        $responses = $idx->searchBatch(["body:rust", $request], 2, trackTotalHits: true);
        $this->assertSame(
            [[5, "eq"], [3, "gte"]],
            array_map(fn ($r) => $this->totalOf($r), $responses)
        );
    }

    public function testSearchBatchCountsNothingByDefault(): void
    {
        $responses = $this->createTotalHitsIndex()->searchBatch(["body:rust"], 2);
        $this->assertNull($this->totalOf($responses[0]));
    }

    public function testSearchBatchRejectsATrackTotalHitsOfAnotherTypeEvenForAnEmptyBatch(): void
    {
        $idx = $this->createTotalHitsIndex();
        $caught = $this->thrownBy(fn () => $idx->searchBatch([], trackTotalHits: "1000"));
        $this->assertInstanceOf(\TypeError::class, $caught);
        $this->assertStringStartsWith("Index::searchBatch: trackTotalHits must be true", $caught->getMessage());
    }

    public function testSearchResponseAndTotalHitsToString(): void
    {
        $idx = $this->createTotalHitsIndex();
        $response = $idx->search("body:rust", 2, trackTotalHits: 3);
        $this->assertSame(
            "SearchResponse(results=2, total_hits=TotalHits(value=3, relation='gte'))",
            (string) $response
        );
        $this->assertSame("TotalHits(value=3, relation='gte')", (string) $response->getTotalHits());
        $this->assertSame("SearchResponse(results=2, total_hits=null)", (string) $idx->search("body:rust", 2));
    }

    // ── API reference (Issue #1613) ──────────────────────────────────────

    /**
     * The English API reference names every parameter and default as PHP
     * takes them, so a named argument written from it works (Issue #1613).
     */
    public function testEnglishApiReferenceMatchesReflection(): void
    {
        $this->assertApiReferenceMatchesReflection(
            "en",
            __DIR__ . "/../../docs/src/laurus-php/api_reference.md"
        );
    }

    /**
     * The Japanese API reference does too (Issue #1613).
     */
    public function testJapaneseApiReferenceMatchesReflection(): void
    {
        $this->assertApiReferenceMatchesReflection(
            "ja",
            __DIR__ . "/../../docs/ja/src/laurus-php/api_reference.md"
        );
    }

    /**
     * Check every signature the API reference at `$path` writes against
     * PHP reflection: the parameters' names and order, and, where the
     * reference gives them, which are optional and their defaults.
     *
     * @param string $label Names the reference in the failure messages.
     * @param string $path  The reference's Markdown file.
     */
    private function assertApiReferenceMatchesReflection(string $label, string $path): void
    {
        $signatures = self::referenceSignatures($path);
        $this->assertNotEmpty($signatures, "no signature found in $path");
        $wrong = [];
        foreach ($signatures as [$class, $method, $params, $line, $withDefaults]) {
            $where = "$label line $line: $class::$method";
            $fqcn = "Laurus\\$class";
            if (!method_exists($fqcn, $method)) {
                $wrong[] = "$where: no such method";
                continue;
            }
            $actual = (new \ReflectionMethod($fqcn, $method))->getParameters();
            $names = array_map(fn ($p) => '$' . $p['name'], $params);
            $actualNames = array_map(fn ($p) => '$' . $p->getName(), $actual);
            if ($names !== $actualNames) {
                $wrong[] = "$where: (" . implode(", ", $names) . "), but PHP takes ("
                    . implode(", ", $actualNames) . ")";
                continue;
            }
            if (!$withDefaults) {
                continue;
            }
            foreach ($params as $i => $param) {
                $p = $actual[$i];
                if ($param['default'] === null) {
                    if ($p->isOptional()) {
                        $wrong[] = "$where: \$" . $param['name'] . " has a default in PHP";
                    }
                    continue;
                }
                if (!$p->isOptional() || !$p->isDefaultValueAvailable()) {
                    $wrong[] = "$where: \$" . $param['name'] . " has no default in PHP";
                    continue;
                }
                [$parsed, $value] = self::parseLiteral($param['default']);
                if (!$parsed || $value !== $p->getDefaultValue()) {
                    $wrong[] = "$where: \$" . $param['name'] . " = " . $param['default']
                        . ", but PHP's default is " . var_export($p->getDefaultValue(), true);
                }
            }
        }
        $this->assertSame([], $wrong, implode("\n", $wrong));
    }

    /**
     * Every signature the API reference at `$path` writes, as
     * `[class, method, params, line, withDefaults]`, `params` being a list of
     * `["name" => ..., "default" => literal or null when required]`.
     *
     * A heading (levels 2 to 4) that names a class starts that class's
     * section, which a heading of the same or a higher level ends. In it,
     * a signature is the first cell of a table row (`name(...)` or
     * `Class::name(...)`), a `new \Laurus\Class(...)` or
     * `\Laurus\Class::name(...)` line in a code block, or a "Parameter"
     * table, which lists the constructor's parameters. Code whose
     * arguments are not all parameters (`string $field = "x"` but not
     * `"body"`) is an example, not a signature, and is skipped.
     *
     * @return list<array{string, string, list<array{name: string, default: ?string}>, int, bool}>
     */
    private static function referenceSignatures(string $path): array
    {
        $lines = file($path, FILE_IGNORE_NEW_LINES);
        $classAt = [];
        $inFence = false;
        $table = null;
        $signatures = [];
        $flushTable = function () use (&$table, &$signatures, &$classAt) {
            if ($table !== null && $table['params'] !== [] && self::currentClass($classAt) !== null) {
                $signatures[] = [
                    self::currentClass($classAt), "__construct", $table['params'],
                    $table['line'], $table['withDefaults'],
                ];
            }
            $table = null;
        };
        // A signature in a code block may run over several lines, as in
        // `\Laurus\GeoDistanceQuery::withinRadius(` ... `): GeoDistanceQuery`.
        $pending = null;
        foreach ($lines as $i => $line) {
            $number = $i + 1;
            if (str_starts_with($line, "```")) {
                $flushTable();
                $inFence = !$inFence;
                $pending = null;
                continue;
            }
            if ($inFence) {
                $code = trim($line);
                if ($pending !== null) {
                    $pending['code'] .= " " . $code;
                    if (!str_contains($code, ")")) {
                        continue;
                    }
                    [$code, $number] = [$pending['code'], $pending['line']];
                    $pending = null;
                } elseif (preg_match('/^(?:new )?\\\\Laurus\\\\[\w:]+\([^)]*$/', $code)) {
                    $pending = ["code" => $code, "line" => $number];
                    continue;
                }
                $code = preg_replace('/\(\s+/', '(', $code);
                if (preg_match('/^new \\\\Laurus\\\\(\w+)\((.*)\);?$/', $code, $m)) {
                    $params = self::parseParams($m[2]);
                    if ($params !== null) {
                        $signatures[] = [$m[1], "__construct", $params, $number, true];
                    }
                } elseif (preg_match('/^\\\\Laurus\\\\(\w+)::(\w+)\((.*)\)(?::\s*\S.*)?;?$/', $code, $m)) {
                    $params = self::parseParams($m[3]);
                    if ($params !== null) {
                        $signatures[] = [$m[1], $m[2], $params, $number, true];
                    }
                }
                continue;
            }
            if (preg_match('/^(#{2,4}) (.+)$/', $line, $m)) {
                $flushTable();
                $level = strlen($m[1]);
                foreach (array_keys($classAt) as $l) {
                    if ($l >= $level) {
                        unset($classAt[$l]);
                    }
                }
                $name = trim($m[2], " `");
                $classAt[$level] = class_exists("Laurus\\$name") ? $name : null;
                continue;
            }
            if (!str_starts_with($line, "|")) {
                $flushTable();
                continue;
            }
            $cells = array_map('trim', explode(" | ", trim($line, "| ")));
            if (preg_match('/^:?-+/', $cells[0])) {
                continue;
            }
            if ($cells[0] === "Parameter" || $cells[0] === "パラメータ" || $cells[0] === "引数") {
                $flushTable();
                $default = array_search("Default", $cells, true);
                if ($default === false) {
                    $default = array_search("デフォルト", $cells, true);
                }
                $table = [
                    "params" => [], "line" => $number,
                    "withDefaults" => $default !== false, "defaultColumn" => $default,
                ];
                continue;
            }
            if ($table !== null) {
                if (preg_match('/^`\$(\w+)`$/', $cells[0], $m)) {
                    $default = null;
                    // `--` marks a required parameter; a default is the
                    // cell's first code span, as in `null` (100), where the
                    // parenthesis gives the value `null` stands for.
                    if ($table['withDefaults']
                        && preg_match('/^`([^`]+)`/', $cells[$table['defaultColumn']] ?? "", $d)) {
                        $default = $d[1];
                    }
                    $table['params'][] = ["name" => $m[1], "default" => $default];
                }
                continue;
            }
            if (preg_match('/^`(?:static\s+)?(?:(\w+)::)?(\w+)\((.*)\)(?::\s*[^`]+)?`$/', $cells[0], $m)) {
                $class = $m[1] !== "" ? $m[1] : self::currentClass($classAt);
                $params = self::parseParams($m[3]);
                if ($class !== null && $params !== null) {
                    $signatures[] = [$class, $m[2], $params, $number, true];
                }
            }
        }
        $flushTable();
        return $signatures;
    }

    /**
     * The class of the innermost heading that names one, if any.
     *
     * @param array<int, ?string> $classAt
     */
    private static function currentClass(array $classAt): ?string
    {
        krsort($classAt);
        foreach ($classAt as $class) {
            if ($class !== null) {
                return $class;
            }
        }
        return null;
    }

    /**
     * Split a written parameter list, such as `string $name, ?int $m = 16`,
     * into names and defaults; `null` when an argument is not a parameter
     * (an example's `"body"`), so the code is not a signature.
     *
     * @return ?list<array{name: string, default: ?string}>
     */
    private static function parseParams(string $list): ?array
    {
        $list = trim($list);
        if ($list === "") {
            return [];
        }
        $params = [];
        // A multi-line signature may end its list with a comma.
        $list = rtrim($list, ", ");
        foreach (preg_split('/,(?=(?:[^"\']*["\'][^"\']*["\'])*[^"\']*$)/', $list) as $part) {
            if (!preg_match('/^(?:[?\\\\\w|]+\s+)?\$(\w+)(?:\s*=\s*(.+))?$/', trim($part), $m)) {
                return null;
            }
            $params[] = ["name" => $m[1], "default" => isset($m[2]) ? trim($m[2]) : null];
        }
        return $params;
    }

    /**
     * Read a default written in the reference: `null`, `true`, `false`, an
     * integer, a float or a quoted string.
     *
     * @return array{bool, mixed} whether it parsed, and its value
     */
    private static function parseLiteral(string $text): array
    {
        $lower = strtolower($text);
        if ($lower === "null") {
            return [true, null];
        }
        if ($lower === "true" || $lower === "false") {
            return [true, $lower === "true"];
        }
        if (preg_match('/^-?\d+$/', $text)) {
            return [true, (int) $text];
        }
        if (preg_match('/^-?\d+\.\d+$/', $text)) {
            return [true, (float) $text];
        }
        if (preg_match('/^"(.*)"$|^\'(.*)\'$/', $text, $m)) {
            return [true, $m[1] !== "" ? $m[1] : ($m[2] ?? "")];
        }
        return [false, null];
    }

    // ── highlightOffsets (Issue #1879) ─────────────────────────────────────
    //
    // The option stores a text field's tokens for highlighting (Issue #596).
    // It used to be fixed to false in the binding; the persisted
    // schema.toml shows what reached the index. The parameter comes last,
    // after positionIncrementGap, so earlier positional callers keep working.

    /** The schema.toml of an index whose text field `body` takes `$args`. */
    private function highlightOffsetsSchemaToml(array $args): string
    {
        $dir = sys_get_temp_dir() . "/laurus_highlight_offsets_" . uniqid();
        mkdir($dir);
        $schema = new Laurus\Schema();
        $schema->addTextField("body", ...$args);
        new Laurus\Index($dir, $schema);
        return file_get_contents($dir . "/schema.toml");
    }

    public function testHighlightOffsetsReachesTheIndexSchema(): void
    {
        $on = $this->highlightOffsetsSchemaToml([true, true, true, true, null, false, 100, true]);
        $this->assertStringContainsString("highlight_offsets = true", $on);
        $off = $this->highlightOffsetsSchemaToml([true, true, true, true, null, false, 100, false]);
        $this->assertStringContainsString("highlight_offsets = false", $off);
    }

    public function testHighlightOffsetsDefaultsToFalse(): void
    {
        $toml = $this->highlightOffsetsSchemaToml([]);
        $this->assertStringContainsString("highlight_offsets = false", $toml);
        $this->assertStringNotContainsString("highlight_offsets = true", $toml);
    }

    // ── readings (Issue #2019) ──────────────────────────────────────────────
    //
    // The option records how a text field's terms are read, so that spell
    // correction can suggest the terms that read as a typed word does. It
    // used to be fixed to false in the binding; the persisted schema.toml
    // shows what reached the index. The parameter comes last, after
    // highlightOffsets, so earlier positional callers keep working.

    public function testReadingsReachesTheIndexSchema(): void
    {
        $on = $this->highlightOffsetsSchemaToml([true, true, true, true, null, false, 100, false, true]);
        $this->assertStringContainsString("readings = true", $on);
        $off = $this->highlightOffsetsSchemaToml([true, true, true, true, null, false, 100, false, false]);
        $this->assertStringContainsString("readings = false", $off);
    }

    public function testReadingsDefaultsToFalse(): void
    {
        $toml = $this->highlightOffsetsSchemaToml([]);
        $this->assertStringContainsString("readings = false", $toml);
        $this->assertStringNotContainsString("readings = true", $toml);
    }

    // ── Spelling suggestions (Issue #1945) ───────────────────────────────

    /**
     * An in-memory index whose `body` is, per document, "search engine",
     * "search index", "engine room" and "engin": "search" is in 2 of them,
     * "engine" in 2 and the misspelling "engin" in 1. It has an Integer
     * field `count` too.
     */
    private function createSuggestIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("body");
        $schema->addIntegerField("count");
        $idx = new Laurus\Index(null, $schema);
        foreach (["search engine", "search index", "engine room", "engin"] as $i => $body) {
            $idx->putDocument("doc{$i}", ["body" => $body]);
        }
        $idx->commit();
        return $idx;
    }

    /** The suggested words of each token, in order. */
    private function suggestedWords(array $response): array
    {
        return array_map(
            fn ($token) => array_map(fn ($s) => $s["word"], $token["suggestions"]),
            $response["tokens"],
        );
    }

    /** What `$call` throws, or null. */
    private function thrown(callable $call): ?\Throwable
    {
        try {
            $call();
        } catch (\Throwable $e) {
            return $e;
        }
        return null;
    }

    public function testSuggestGivesEachTokenItsSuggestions(): void
    {
        $idx = $this->createSuggestIndex();
        $response = $idx->suggest("body", "serch engne");
        $located = array_map(
            fn ($t) => [$t["token"], $t["startOffset"], $t["endOffset"]],
            $response["tokens"],
        );
        $this->assertSame([["serch", 0, 5], ["engne", 6, 11]], $located);
        $this->assertSame([["search"], ["engine", "engin"]], $this->suggestedWords($response));
        // "search" is 1 edit from "serch", whose length is 5, and is in 2
        // documents.
        $search = $response["tokens"][0]["suggestions"][0];
        $this->assertEqualsWithDelta(0.8, $search["score"], 1e-6);
        $this->assertSame(2, $search["freq"]);
    }

    public function testSuggestListsATokenWithoutSuggestions(): void
    {
        $idx = $this->createSuggestIndex();
        // Each token names its field, as a search's spell correction does
        // (Issue #1960).
        $this->assertSame(
            ["tokens" => [[
                "field" => "body",
                "token" => "search",
                "startOffset" => 0,
                "endOffset" => 6,
                "suggestions" => [],
            ]]],
            $idx->suggest("body", "search"),
        );
        $this->assertSame(["tokens" => []], $idx->suggest("body", ""));
    }

    public function testSuggestPassesEachSettingToTheEngine(): void
    {
        $idx = $this->createSuggestIndex();
        $words = fn (...$args) => $this->suggestedWords($idx->suggest(...$args));
        // "engin" is in the index, so by default it gets no suggestions.
        $this->assertSame([[]], $words("body", "engin"));
        foreach (["always", "MORE_POPULAR"] as $mode) {
            $this->assertSame([["engine"]], $words("body", "engin", suggestMode: $mode), $mode);
        }
        // "engine", in 2 documents, gets "engin", in 1, only in the mode
        // that suggests words fewer documents hold.
        $this->assertSame([["engin"]], $words("body", "engine", suggestMode: "always", maxQueryFrequency: 3.0));
        $this->assertSame([[]], $words("body", "engine", suggestMode: "more_popular", maxQueryFrequency: 3.0));
        // "search" is 2 edits from "serh".
        $this->assertSame([["search"]], $words("body", "serh"));
        $this->assertSame([[]], $words("body", "serh", maxEdits: 1));
        // No term starts as "angine" does; with no shared prefix, "engine"
        // is 1 edit away ("engin", 2 edits away, still has to share the
        // first code point).
        $this->assertSame([[]], $words("body", "angine"));
        $this->assertSame([["engine"]], $words("body", "angine", minPrefix: 0));
        // "engin" is 1 edit from "engim" and in 1 document; "engine" is 2
        // edits away and in 2 documents.
        $this->assertSame([["engin", "engine"]], $words("body", "engim"));
        $this->assertSame([["engin"]], $words("body", "engim", numSug: 1));
        $this->assertSame([["engine", "engin"]], $words("body", "engim", comparator: "frequency"));
        $this->assertSame([[]], $words("body", "engim", minQueryLength: 6));
        $this->assertSame([[]], $words("body", "engim", minQueryLength: 2, maxQueryLength: 4));
        $this->assertSame([["engin"]], $words("body", "engim", accuracy: 0.7));
        // Issue #1994: "engine" scores 0.6 by the internal distance, under an
        // accuracy of 0.7, and 0.89 by Jaro-Winkler.
        $this->assertSame(
            [["engin", "engine"]],
            $words("body", "engim", accuracy: 0.7, stringDistance: "JARO_WINKLER"),
        );
        $this->assertSame([["engine"]], $words("body", "engim", thresholdFrequency: 1.0));
        // The other settings at their defaults change nothing, and null is
        // the same as leaving an argument out.
        $this->assertSame(
            [["engin", "engine"]],
            $words("body", "engim", minPrefix: 1, maxInspections: 5, numSug: null),
        );
    }

    public function testSuggestRefusesAnInvalidSetting(): void
    {
        $idx = $this->createSuggestIndex();
        $cases = [
            [["numSug" => 0], \ValueError::class, "num_sug must be 1 or more"],
            [["maxInspections" => 0], \ValueError::class, "max_inspections must be 1 or more"],
            [["maxEdits" => 3], \ValueError::class, "max_edits"],
            [["accuracy" => NAN], \ValueError::class, "accuracy must be finite"],
            [["suggestMode" => "missing"], \ValueError::class, 'unknown suggest mode "missing"'],
            [["comparator" => "sort"], \ValueError::class, 'unknown comparator "sort"'],
            [["stringDistance" => "hamming"], \ValueError::class, 'unknown string distance "hamming"'],
            [["numSug" => -1], \ValueError::class, "Index::suggest: numSug must be at least 0, got -1"],
            [["numSug" => 4294967296], \ValueError::class, "Index::suggest: numSug is too large, got 4294967296"],
            [["size" => 3], \Error::class, "Unknown named parameter \$size"],
        ];
        foreach ($cases as [$arguments, $class, $message]) {
            $e = $this->thrown(fn () => $idx->suggest("body", "serch", ...$arguments));
            // var_export, since json_encode gives false for NAN.
            $label = var_export($arguments, true);
            $this->assertInstanceOf($class, $e, $label);
            $this->assertStringContainsString($message, $e->getMessage(), $label);
        }
    }

    public function testSuggestRefusesAFieldThatIsNotAnIndexedTextField(): void
    {
        $idx = $this->createSuggestIndex();
        foreach ([
            "nope" => "unknown field 'nope'",
            "_id" => "holds the document ids",
            "count" => "is not a Text field",
        ] as $field => $message) {
            $e = $this->thrown(fn () => $idx->suggest($field, "serch"));
            $this->assertInstanceOf(\ValueError::class, $e, $field);
            $this->assertStringContainsString($message, $e->getMessage(), $field);
        }
    }

    // ── A search's spell correction (Issue #1960) ──────────────────────────

    /** The suggest index, with `body` its default field. */
    private function createSpellCorrectionIndex(): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("body");
        $schema->addIntegerField("count");
        $schema->setDefaultFields(["body"]);
        $idx = new Laurus\Index(null, $schema);
        foreach (["search engine", "search index", "engine room", "engin"] as $i => $body) {
            $idx->putDocument("doc{$i}", ["body" => $body]);
        }
        $idx->commit();
        return $idx;
    }

    /** The suggested words of each word of the query, in order. */
    private function correctedWords(Laurus\SearchResponse $response): array
    {
        return array_map(
            fn ($token) => array_map(fn ($s) => $s["word"], $token["suggestions"]),
            $response->getSpellCorrection()->getSuggestions(),
        );
    }

    /** The sorted ids of the response's results. */
    private function resultIds(Laurus\SearchResponse $response): array
    {
        $ids = array_map(fn ($r) => $r->getId(), $response->getResults());
        sort($ids);
        return $ids;
    }

    public function testSpellCorrectionReportsWhatItFound(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $response = $idx->search("serch engne", trackTotalHits: true, spellCorrection: []);
        $correction = $response->getSpellCorrection();
        $this->assertInstanceOf(Laurus\SpellCorrectionResult::class, $correction);
        // Each word as a token of `suggest`, with its field and its byte
        // offsets in the query string; one suggestion each by default.
        $located = array_map(
            fn ($t) => [$t["field"], $t["token"], $t["startOffset"], $t["endOffset"]],
            $correction->getSuggestions(),
        );
        $this->assertSame([["body", "serch", 0, 5], ["body", "engne", 6, 11]], $located);
        $this->assertSame([["search"], ["engine"]], $this->correctedWords($response));
        $search = $correction->getSuggestions()[0]["suggestions"][0];
        $this->assertEqualsWithDelta(0.8, $search["score"], 1e-6);
        $this->assertSame(2, $search["freq"]);
        $collations = $correction->getCollations();
        $this->assertCount(1, $collations);
        $this->assertSame("search engine", $collations[0]["query"]);
        // The words it replaced, with their byte offsets in the query
        // string (Issue #1991).
        $this->assertSame(
            [
                ["token" => "serch", "startOffset" => 0, "endOffset" => 5, "word" => "search"],
                ["token" => "engne", "startOffset" => 6, "endOffset" => 11, "word" => "engine"],
            ],
            $collations[0]["corrections"],
        );
        // The collation is counted as `$trackTotalHits` asks, and the
        // results stay the query's: it found none.
        $this->assertSame(3, $collations[0]["totalHits"]->getValue());
        $this->assertSame("eq", $collations[0]["totalHits"]->getRelation());
        $this->assertFalse($correction->isReplaced());
        $this->assertSame([], $response->getResults());
        $this->assertSame(0, $response->getTotalHits()->getValue());
    }

    public function testSpellCorrectionIsNullUnlessAskedFor(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $this->assertNull($idx->search("serch engne")->getSpellCorrection());
        // Without a total asked for, the collation has none either.
        $correction = $idx->search("serch engne", spellCorrection: [])->getSpellCorrection();
        $this->assertSame(["search engine"], array_column($correction->getCollations(), "query"));
        $this->assertNull($correction->getCollations()[0]["totalHits"]);
        // "search" is in the index, so there is no collation.
        $this->assertSame(
            [],
            $idx->search("search", spellCorrection: [])->getSpellCorrection()->getCollations(),
        );
    }

    public function testSpellCorrectionReturnsSeveralCollationsBestFirst(): void
    {
        // Issue #1991: "engim" suggests "engin" (1 edit) and "engine" (2),
        // and both find documents.
        $idx = $this->createSpellCorrectionIndex();
        $settings = ["num_sug" => 2, "max_collation_tries" => 2, "max_collations" => 2];
        $correction = $idx->search("engim", spellCorrection: $settings)->getSpellCorrection();
        $this->assertSame(["engin", "engine"], array_column($correction->getCollations(), "query"));
        // One collation by default.
        $correction = $idx->search("engim", spellCorrection: ["num_sug" => 2])->getSpellCorrection();
        $this->assertSame(["engin"], array_column($correction->getCollations(), "query"));
        $this->assertStringContainsString("collations=1", (string) $correction);
    }

    public function testSpellCorrectionReplaceBelowReplacesTheResults(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $response = $idx->search("serch", spellCorrection: ["replace_below" => 1]);
        $this->assertTrue($response->getSpellCorrection()->isReplaced());
        $this->assertSame("search", $response->getSpellCorrection()->getCollations()[0]["query"]);
        $this->assertSame(["doc0", "doc1"], $this->resultIds($response));
    }

    public function testSpellCorrectionPassesEachSettingToTheEngine(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $corrected = fn (string $query, array $settings = []) =>
            $this->correctedWords($idx->search($query, spellCorrection: $settings));
        // `suggest_below` 0 never asks; the default, 10, asks below 10
        // documents.
        $this->assertSame([], $corrected("serch", ["suggest_below" => 0]));
        $this->assertSame([["search"]], $corrected("serch", ["suggest_below" => 10]));
        // "engin" is in the index, so by default it gets no suggestions. In
        // "always", a word the index holds is its own first suggestion,
        // before the `num_sug` the checker gives, as in Solr.
        $this->assertSame([[]], $corrected("engin"));
        $this->assertSame([["engin", "engine"]], $corrected("engin", ["suggest_mode" => "ALWAYS"]));
        $this->assertSame([["engine"]], $corrected("engin", ["suggest_mode" => "more_popular"]));
        // "engine", in 2 documents, is checked only below
        // `max_query_frequency` documents (by default 1 of these 4).
        $held = ["suggest_mode" => "always", "num_sug" => 2];
        $this->assertSame([["engine"]], $corrected("engine", $held));
        $this->assertSame(
            [["engine", "engin"]],
            $corrected("engine", $held + ["max_query_frequency" => 3]),
        );
        // "search" is 2 edits from "serh".
        $this->assertSame([["search"]], $corrected("serh"));
        $this->assertSame([[]], $corrected("serh", ["max_edits" => 1]));
        // No term starts as "angine" does.
        $this->assertSame([[]], $corrected("angine"));
        $this->assertSame([["engine"]], $corrected("angine", ["min_prefix" => 0]));
        // "engin" is 1 edit from "engim" and in 1 document; "engine" is 2
        // edits away and in 2 documents. A correction gets 1 suggestion per
        // word by default, not `suggest`'s 5.
        $this->assertSame([["engin"]], $corrected("engim"));
        $this->assertSame([["engin", "engine"]], $corrected("engim", ["num_sug" => 2]));
        $this->assertSame(
            [["engine", "engin"]],
            $corrected("engim", ["num_sug" => 2, "comparator" => "frequency"]),
        );
        $this->assertSame([["engin"]], $corrected("engim", ["num_sug" => 2, "accuracy" => 0.7]));
        // Issue #1994: Jaro-Winkler scores "engine" 0.89, over the accuracy.
        $this->assertSame(
            [["engin", "engine"]],
            $corrected("engim", ["num_sug" => 2, "accuracy" => 0.7, "string_distance" => "jaro_winkler"]),
        );
        $this->assertSame(
            [["engine"]],
            $corrected("engim", ["num_sug" => 2, "threshold_frequency" => 1]),
        );
        $this->assertSame([[]], $corrected("engim", ["min_query_length" => 6]));
        $this->assertSame([[]], $corrected("engim", ["max_query_length" => 4, "min_query_length" => 2]));
        $this->assertSame([["engin"]], $corrected("engim", ["max_inspections" => 5]));
        // A word with no field is checked in `field`, which must be an
        // indexed Text field.
        foreach (["nope" => "unknown field 'nope'", "count" => "is not a Text field"] as $field => $message) {
            $e = $this->thrown(fn () => $idx->search("serch", spellCorrection: ["field" => $field]));
            $this->assertInstanceOf(\ValueError::class, $e, $field);
            $this->assertStringContainsString($message, $e->getMessage(), $field);
        }
    }

    public function testSpellCorrectionKeyOfNullKeepsItsDefault(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $settings = ["num_sug" => null, "field" => null, "comparator" => null, "replace_below" => null];
        $response = $idx->search("engim", spellCorrection: $settings);
        $this->assertSame([["engin"]], $this->correctedWords($response));
        $this->assertFalse($response->getSpellCorrection()->isReplaced());
        // `null` for the whole asks for no correction.
        $this->assertNull($idx->search("engim", spellCorrection: null)->getSpellCorrection());
    }

    public function testSpellCorrectionRefusesAnInvalidSetting(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $cases = [
            [["num_sug" => 0], \ValueError::class, "num_sug must be 1 or more"],
            [["max_collations" => 0], \ValueError::class, "max_collations must be 1 or more"],
            [["max_collation_tries" => 0], \ValueError::class, "max_collation_tries must be 1 or more"],
            [
                ["max_collation_tries" => 101],
                \ValueError::class,
                "more than the engine's max_collation_tries (100)",
            ],
            [
                ["max_collations" => "2"],
                \TypeError::class,
                "Index::search: spellCorrection['max_collations'] must be an int, got a value of type String",
            ],
            [["max_inspections" => 0], \ValueError::class, "max_inspections must be 1 or more"],
            [["max_edits" => 3], \ValueError::class, "max_edits"],
            [["accuracy" => NAN], \ValueError::class, "accuracy must be finite"],
            [
                ["suggest_mode" => "missing"],
                \ValueError::class,
                "Index::search: spellCorrection['suggest_mode']: Invalid argument: unknown suggest mode",
            ],
            [
                ["comparator" => "sort"],
                \ValueError::class,
                "Index::search: spellCorrection['comparator']: Invalid argument: unknown comparator",
            ],
            [
                ["string_distance" => "hamming"],
                \ValueError::class,
                "Index::search: spellCorrection['string_distance']: Invalid argument: unknown string distance",
            ],
            [["size" => 3], \ValueError::class, "Index::search: unknown key 'size' in spellCorrection"],
            [[1, 2], \ValueError::class, "Index::search: unknown key '0' in spellCorrection"],
            [
                ["num_sug" => -1],
                \ValueError::class,
                "Index::search: spellCorrection['num_sug'] must be at least 0, got -1",
            ],
            [
                ["num_sug" => 4294967296],
                \ValueError::class,
                "Index::search: spellCorrection['num_sug'] is too large, got 4294967296",
            ],
            [
                ["replace_below" => -1],
                \ValueError::class,
                "Index::search: spellCorrection['replace_below'] must be at least 0, got -1",
            ],
            [
                ["num_sug" => "3"],
                \TypeError::class,
                "Index::search: spellCorrection['num_sug'] must be an int, got a value of type String",
            ],
            [
                ["num_sug" => 2.5],
                \TypeError::class,
                "Index::search: spellCorrection['num_sug'] must be an int, got a value of type Double",
            ],
            [
                ["accuracy" => "high"],
                \TypeError::class,
                "Index::search: spellCorrection['accuracy'] must be a float or an int",
            ],
            [
                ["field" => 3],
                \TypeError::class,
                "Index::search: spellCorrection['field'] must be a string, got a value of type Long",
            ],
            ["replace_below", \TypeError::class, "Index::search: spellCorrection must be an array"],
        ];
        foreach ($cases as [$settings, $class, $message]) {
            $e = $this->thrown(fn () => $idx->search("serch", spellCorrection: $settings));
            // var_export, since json_encode gives false for NAN.
            $label = var_export($settings, true);
            $this->assertInstanceOf($class, $e, $label);
            $this->assertStringContainsString($message, $e->getMessage(), $label);
        }
    }

    /** An in-memory index of `$bodies` in `body`, its default field. */
    private function createIndexOfBodies(string ...$bodies): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addTextField("body");
        $schema->setDefaultFields(["body"]);
        $idx = new Laurus\Index(null, $schema);
        foreach ($bodies as $i => $body) {
            $idx->putDocument("doc{$i}", ["body" => $body]);
        }
        $idx->commit();
        return $idx;
    }

    /** The queries of the collations `$query` gets with `$settings`. */
    private function collationQueries(Laurus\Index $idx, string $query, array $settings): array
    {
        $correction = $idx->search($query, spellCorrection: $settings)->getSpellCorrection();
        return array_column($correction->getCollations(), "query");
    }

    public function testSpellCorrectionSplitsAndJoinsWordsWhenAsked(): void
    {
        // Issue #1998: a word written as one is split, and two written
        // apart are joined, only with the switch.
        $split = $this->createIndexOfBodies("ice cream", "vanilla");
        $this->assertSame([], $this->collationQueries($split, "icecream", []));
        $this->assertSame(['"ice cream"'], $this->collationQueries($split, "icecream", ["break_words" => true]));
        $this->assertSame([], $this->collationQueries($split, "icecream", ["break_words" => null]));
        $join = $this->createIndexOfBodies("icecream parlor");
        $this->assertSame([], $this->collationQueries($join, "ice cream", []));
        $this->assertSame(["icecream"], $this->collationQueries($join, "ice cream", ["combine_words" => true]));
        $this->assertSame([], $this->collationQueries($join, "ice cream", ["combine_words" => false]));
        foreach (["break_words", "combine_words"] as $key) {
            $e = $this->thrown(fn () => $join->search("ice cream", spellCorrection: [$key => 1]));
            $this->assertInstanceOf(\TypeError::class, $e, $key);
            $this->assertStringContainsString(
                "Index::search: spellCorrection['{$key}'] must be a bool, got a value of type Long",
                $e->getMessage(),
                $key,
            );
        }
    }

    public function testSpellCorrectionCannotCorrectAQueryObject(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $e = $this->thrown(
            fn () => $idx->search(new Laurus\TermQuery("body", "serch"), spellCorrection: []),
        );
        $this->assertInstanceOf(\ValueError::class, $e);
        $this->assertStringContainsString("must be a query string", $e->getMessage());
    }

    public function testSpellCorrectionInSearchBatchCorrectsEachQuery(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $plain = new Laurus\SearchRequest(query: "engne");
        $responses = $idx->searchBatch(
            ["serch", "engne", $plain],
            spellCorrection: ["replace_below" => 1],
        );
        $this->assertSame("search", $responses[0]->getSpellCorrection()->getCollations()[0]["query"]);
        $this->assertSame("engine", $responses[1]->getSpellCorrection()->getCollations()[0]["query"]);
        $this->assertSame(["doc0", "doc1"], $this->resultIds($responses[0]));
        $this->assertSame(["doc0", "doc2"], $this->resultIds($responses[1]));
        // A SearchRequest uses its own.
        $this->assertNull($responses[2]->getSpellCorrection());
        $this->assertSame([], $responses[2]->getResults());
        $e = $this->thrown(fn () => $idx->searchBatch(["serch"], spellCorrection: ["size" => 1]));
        $this->assertInstanceOf(\ValueError::class, $e);
        $this->assertStringContainsString("Index::searchBatch: unknown key 'size'", $e->getMessage());
    }

    public function testSpellCorrectionInASearchRequest(): void
    {
        $idx = $this->createSpellCorrectionIndex();
        $request = new Laurus\SearchRequest(query: "serch", spellCorrection: ["replace_below" => 1]);
        $response = $idx->search($request);
        $this->assertTrue($response->getSpellCorrection()->isReplaced());
        $this->assertSame(["doc0", "doc1"], $this->resultIds($response));
        // `search`'s own argument does not override the request's.
        $response = $idx->search($request, spellCorrection: ["suggest_below" => 0]);
        $this->assertTrue($response->getSpellCorrection()->isReplaced());
        $e = $this->thrown(
            fn () => new Laurus\SearchRequest(query: "serch", spellCorrection: ["size" => 1]),
        );
        $this->assertInstanceOf(\ValueError::class, $e);
        $this->assertStringContainsString("SearchRequest: unknown key 'size'", $e->getMessage());
    }

    // ── Phrase suggestions and a language model (Issue #2004) ─────────────

    /**
     * An in-memory index of `$bodies`, each in `body`, its default field,
     * and in `body_lm`, analyzed with lowercased words and their shingles
     * of up to 3 words; with an Integer field `count`.
     */
    private function createShingleIndex(string ...$bodies): Laurus\Index
    {
        $schema = new Laurus\Schema();
        $schema->addAnalyzer(
            "shingles",
            ["type" => "regex"],
            tokenFilters: [["type" => "lowercase"], ["type" => "shingle", "max_shingle_size" => 3]],
        );
        $schema->addTextField("body");
        $schema->addTextField("body_lm", analyzer: "shingles");
        $schema->addIntegerField("count");
        $schema->setDefaultFields(["body"]);
        $idx = new Laurus\Index(null, $schema);
        foreach ($bodies as $i => $body) {
            $idx->putDocument("doc{$i}", ["body" => $body, "body_lm" => $body]);
        }
        $idx->commit();
        return $idx;
    }

    /** The texts of a phrase suggest response's suggestions, best first. */
    private function phraseTexts(array $response): array
    {
        return array_column($response["suggestions"], "text");
    }

    /** The score of each suggestion, by its text. */
    private function phraseScores(array $response): array
    {
        return array_column($response["suggestions"], "score", "text");
    }

    public function testSuggestPhraseCorrectsAPhraseByTheNextWord(): void
    {
        // Elasticsearch's example: the field of shingles holds the bigram
        // "nobel prize", so "nobel" wins over "noble", which it holds too.
        $idx = $this->createShingleIndex("noble warriors", "nobel prize");
        $response = $idx->suggestPhrase(
            "body_lm",
            "noble prize",
            suggestMode: "always",
            preTag: "<em>",
            postTag: "</em>",
        );
        $this->assertCount(1, $response["suggestions"]);
        $suggestion = $response["suggestions"][0];
        $this->assertSame("nobel prize", $suggestion["text"]);
        $this->assertSame("<em>nobel</em> prize", $suggestion["highlighted"]);
        $this->assertGreaterThan(0.0, $suggestion["score"]);
        // Without the tags there is no highlight.
        $this->assertSame(
            ["suggestions" => [["text" => "nobel prize", "score" => $suggestion["score"], "highlighted" => null]]],
            $idx->suggestPhrase("body_lm", "noble prize", suggestMode: "always"),
        );
        // In the default mode both words are in the field, so neither gets
        // candidates; "nobl" is not, and gets "nobel" and "noble".
        $this->assertSame(["suggestions" => []], $idx->suggestPhrase("body_lm", "noble prize"));
        $this->assertSame(
            ["nobel prize", "noble prize"],
            $this->phraseTexts($idx->suggestPhrase("body_lm", "nobl prize")),
        );
    }

    public function testSuggestPhrasePassesEachSettingToTheEngine(): void
    {
        $idx = $this->createShingleIndex("noble warriors", "nobel prize");
        // "noble" is in the index, so it gets candidates only in "always",
        // and with a confidence of 0 the text as written is returned too.
        $suggest = fn (...$settings) => $idx->suggestPhrase(
            "body_lm",
            "noble prize",
            ...($settings + ["suggestMode" => "always", "confidence" => 0.0]),
        );
        $every = $suggest();
        $this->assertSame(["nobel prize", "noble prize"], $this->phraseTexts($every));
        // `$confidence`, 1.0 by default, keeps only the suggestions that
        // score above the text as written.
        $this->assertSame(
            ["nobel prize"],
            $this->phraseTexts($idx->suggestPhrase("body_lm", "noble prize", suggestMode: "always")),
        );
        $this->assertSame(["nobel prize"], $this->phraseTexts($suggest(size: 1)));
        // Without the bigram, "noble" is the more likely word: by unigrams
        // only, or with a separator the field's shingles do not have.
        $this->assertSame(["noble prize", "nobel prize"], $this->phraseTexts($suggest(gramSize: 1)));
        $this->assertSame(["noble prize", "nobel prize"], $this->phraseTexts($suggest(separator: "_")));
        // A text of `$tokenLimit` words or more gets no suggestion.
        $this->assertSame([], $this->phraseTexts($suggest(tokenLimit: 2)));
        // A word kept as written scores lower with a lower likelihood.
        $this->assertLessThan(
            $this->phraseScores($every)["noble prize"],
            $this->phraseScores($suggest(realWordErrorLikelihood: 0.5))["noble prize"],
        );
        // Each smoothing scores the n-grams the field lacks its own way;
        // stupid backoff with its default discount is the default.
        foreach ([
            ["stupid_backoff" => ["discount" => 0.3]],
            ["laplace" => ["alpha" => 0.7]],
            ["linear_interpolation" => ["trigram_lambda" => 0.5, "bigram_lambda" => 0.3, "unigram_lambda" => 0.2]],
        ] as $smoothing) {
            $this->assertNotSame(
                $this->phraseScores($every),
                $this->phraseScores($suggest(smoothing: $smoothing)),
                json_encode($smoothing),
            );
        }
        $this->assertSame($every, $suggest(smoothing: ["stupid_backoff" => []]));
        $this->assertSame(
            $suggest(smoothing: ["laplace" => ["alpha" => 0.5]]),
            $suggest(smoothing: ["laplace" => ["alpha" => null]]),
        );
        // A model set to null is left out, and so is the whole smoothing.
        $this->assertSame(
            $suggest(smoothing: ["laplace" => ["alpha" => 0.7]]),
            $suggest(smoothing: ["laplace" => ["alpha" => 0.7], "stupid_backoff" => null]),
        );
        $this->assertSame($every, $suggest(smoothing: null));
        // Levenshtein divides the edits by the longer length.
        $this->assertLessThan(
            $this->phraseScores($every)["nobel prize"],
            $this->phraseScores($suggest(stringDistance: "levenshtein"))["nobel prize"],
        );
        // The candidates' checker: each of these leaves "noble" no
        // candidate.
        foreach ([
            ["minPrefix" => 4],
            ["minQueryLength" => 6],
            ["maxQueryLength" => 4, "minQueryLength" => 2],
            ["accuracy" => 0.9],
            ["thresholdFrequency" => 2.0],
        ] as $settings) {
            $this->assertSame(["noble prize"], $this->phraseTexts($suggest(...$settings)), json_encode($settings));
        }
        // The other settings change nothing here; the engine checks each.
        foreach ([
            [["size" => 0], "size must be 1 to 100, got 0"],
            [["gramSize" => 0], "gram_size must be 1 or more, got 0"],
            [["realWordErrorLikelihood" => 0.0], "real_word_error_likelihood must be finite and above 0"],
            [["confidence" => -1.0], "confidence must be finite and at least 0"],
            [["maxErrors" => 0.0], "max_errors must be finite and above 0"],
            [["separator" => ""], "separator must not be empty"],
            [["tokenLimit" => 0], "token_limit must be 1 to 1000, got 0"],
            [["numSug" => 0], "num_sug must be 1 or more"],
            [["maxEdits" => 3], "max_edits"],
            [["maxInspections" => 0], "max_inspections must be 1 or more"],
            [["maxQueryFrequency" => NAN], "max_query_frequency must be finite"],
            [["suggestMode" => "missing"], 'unknown suggest mode "missing"'],
            [["comparator" => "sort"], 'unknown comparator "sort"'],
            [["stringDistance" => "hamming"], 'unknown string distance "hamming"'],
        ] as [$settings, $message]) {
            $e = $this->thrown(fn () => $suggest(...$settings));
            $label = var_export($settings, true);
            $this->assertInstanceOf(\ValueError::class, $e, $label);
            $this->assertStringContainsString($message, $e->getMessage(), $label);
        }
    }

    public function testSuggestPhraseRefusesAMalformedSmoothing(): void
    {
        $idx = $this->createShingleIndex("noble warriors", "nobel prize");
        $cases = [
            [
                "laplace",
                \TypeError::class,
                "Index::suggestPhrase: smoothing must be an array, got a value of type String",
            ],
            [
                [],
                \ValueError::class,
                "Index::suggestPhrase: smoothing must have exactly one of 'stupid_backoff', 'laplace' and "
                    . "'linear_interpolation'",
            ],
            [["laplace" => [], "stupid_backoff" => []], \ValueError::class, "smoothing must have exactly one of"],
            [
                ["laplaces" => []],
                \ValueError::class,
                "Index::suggestPhrase: unknown key 'laplaces' in smoothing, expected one of stupid_backoff, ",
            ],
            [
                ["laplace" => 0.5],
                \TypeError::class,
                "Index::suggestPhrase: smoothing['laplace'] must be an array, got a value of type Double",
            ],
            [
                ["laplace" => ["beta" => 1]],
                \ValueError::class,
                "Index::suggestPhrase: unknown key 'beta' in smoothing['laplace'], expected one of alpha",
            ],
            [
                ["laplace" => ["alpha" => "0.5"]],
                \TypeError::class,
                "Index::suggestPhrase: smoothing['laplace']['alpha'] must be a float or an int",
            ],
            [
                ["stupid_backoff" => ["alpha" => 0.5]],
                \ValueError::class,
                "unknown key 'alpha' in smoothing['stupid_backoff']",
            ],
            [
                ["linear_interpolation" => ["trigram_lambda" => 0.5, "bigram_lambda" => 0.5]],
                \ValueError::class,
                "Index::suggestPhrase: smoothing['linear_interpolation']['unigram_lambda'] is required",
            ],
            // The engine checks the values.
            [["laplace" => ["alpha" => -1]], \ValueError::class, "alpha must be finite and above 0"],
            [["stupid_backoff" => ["discount" => 0]], \ValueError::class, "discount must be finite and above 0"],
            [
                ["linear_interpolation" => ["trigram_lambda" => 0.5, "bigram_lambda" => 0.5, "unigram_lambda" => 0.5]],
                \ValueError::class,
                "the lambdas must sum to 1",
            ],
        ];
        foreach ($cases as [$smoothing, $class, $message]) {
            $e = $this->thrown(fn () => $idx->suggestPhrase("body_lm", "noble prize", smoothing: $smoothing));
            $label = var_export($smoothing, true);
            $this->assertInstanceOf($class, $e, $label);
            $this->assertStringContainsString($message, $e->getMessage(), $label);
        }
    }

    public function testSuggestPhraseRefusesAnInvalidArgument(): void
    {
        $idx = $this->createShingleIndex("noble warriors", "nobel prize");
        $cases = [
            [["preTag" => "<em>"], \ValueError::class, "Index::suggestPhrase: preTag and postTag must be set together"],
            [["postTag" => "</em>"], \ValueError::class, "Index::suggestPhrase: preTag and postTag must be set together"],
            [["sise" => 3], \Error::class, "Unknown named parameter \$sise"],
            [["size" => -1], \ValueError::class, "Index::suggestPhrase: size must be at least 0, got -1"],
            [
                ["tokenLimit" => 4294967296],
                \ValueError::class,
                "Index::suggestPhrase: tokenLimit is too large, got 4294967296",
            ],
            [["numSug" => -1], \ValueError::class, "Index::suggestPhrase: numSug must be at least 0, got -1"],
            // Issue #2019: body_lm records no readings.
            [["readings" => true], \ValueError::class, "records no readings"],
        ];
        foreach ($cases as [$arguments, $class, $message]) {
            $e = $this->thrown(fn () => $idx->suggestPhrase("body_lm", "noble prize", ...$arguments));
            $label = var_export($arguments, true);
            $this->assertInstanceOf($class, $e, $label);
            $this->assertStringContainsString($message, $e->getMessage(), $label);
        }
        foreach ([
            "nope" => "unknown field 'nope'",
            "_id" => "holds the document ids",
            "count" => "is not a Text field",
        ] as $field => $message) {
            $e = $this->thrown(fn () => $idx->suggestPhrase($field, "noble prize"));
            $this->assertInstanceOf(\ValueError::class, $e, $field);
            $this->assertStringContainsString($message, $e->getMessage(), $field);
        }
    }

    /** The queries of the collations of "bxll game" with `$languageModel`. */
    private function modeledCollations(Laurus\Index $idx, mixed $languageModel): array
    {
        $settings = [
            "num_sug" => 2,
            "max_collations" => 2,
            "max_collation_tries" => 2,
            "language_model" => $languageModel,
        ];
        return $this->collationQueries($idx, "bxll game", $settings);
    }

    public function testSpellCorrectionOrdersItsCollationsByALanguageModel(): void
    {
        // "bell" is the more frequent word, so Solr's order tries "bell
        // game" first; the field of shingles holds "ball game", so the
        // language model tries it first.
        $idx = $this->createShingleIndex("ball game", "bell tower", "bell tower", "bell tower");
        $this->assertSame(["bell game", "ball game"], $this->modeledCollations($idx, null));
        $model = ["field" => "body_lm"];
        $this->assertSame(["ball game", "bell game"], $this->modeledCollations($idx, $model));
        // Each setting reaches the model: by unigrams only, or with a
        // separator the field's shingles do not have, "bell" wins again.
        foreach ([["gram_size" => 1], ["separator" => "_"]] as $settings) {
            $this->assertSame(
                ["bell game", "ball game"],
                $this->modeledCollations($idx, $model + $settings),
                json_encode($settings),
            );
        }
        foreach ([
            ["max_errors" => 1, "real_word_error_likelihood" => 0.5],
            ["smoothing" => ["laplace" => ["alpha" => 0.5]], "gram_size" => null],
            ["smoothing" => ["stupid_backoff" => ["discount" => 0.5]]],
            ["smoothing" => ["linear_interpolation" => [
                "trigram_lambda" => 0.5,
                "bigram_lambda" => 0.3,
                "unigram_lambda" => 0.2,
            ]]],
        ] as $settings) {
            $this->assertSame(
                ["ball game", "bell game"],
                $this->modeledCollations($idx, $model + $settings),
                json_encode($settings),
            );
        }
        // A SearchRequest carries it.
        $request = new Laurus\SearchRequest(
            query: "bxll game",
            spellCorrection: ["num_sug" => 2, "max_collations" => 2, "max_collation_tries" => 2, "language_model" => $model],
        );
        $this->assertSame(
            ["ball game", "bell game"],
            array_column($idx->search($request)->getSpellCorrection()->getCollations(), "query"),
        );
    }

    public function testSpellCorrectionPassesConfidenceAndReadingsToTheEngine(): void
    {
        // Issue #2019: no collation scores above the query as written times
        // a huge confidence, so none is tried; readings needs a language
        // model and a field that records readings, which these do not.
        $idx = $this->createShingleIndex("ball game", "bell tower", "bell tower", "bell tower");
        $model = ["field" => "body_lm"];
        $this->assertSame(["ball game", "bell game"], $this->modeledCollations($idx, $model + ["confidence" => 0]));
        $this->assertSame([], $this->modeledCollations($idx, $model + ["confidence" => 1e9]));
        foreach ([
            [["readings" => true], \ValueError::class, "readings needs a language_model"],
            [["readings" => true, "language_model" => $model], \ValueError::class, "records no readings"],
            [["readings" => 1], \TypeError::class, "spellCorrection['readings'] must be a bool"],
        ] as [$settings, $class, $message]) {
            $e = $this->thrown(fn () => $this->collationQueries($idx, "bxll game", $settings));
            $this->assertInstanceOf($class, $e, $message);
            $this->assertStringContainsString($message, $e->getMessage());
        }
        $this->assertSame(
            ["bell game", "ball game"],
            $this->collationQueries($idx, "bxll game", [
                "num_sug" => 2,
                "max_collations" => 2,
                "max_collation_tries" => 2,
                "readings" => false,
            ]),
        );
    }

    public function testSpellCorrectionRefusesAMalformedLanguageModel(): void
    {
        $idx = $this->createShingleIndex("ball game", "bell tower");
        $cases = [
            [
                "body_lm",
                \TypeError::class,
                "Index::search: spellCorrection['language_model'] must be an array, got a value of type String",
            ],
            [[], \ValueError::class, "Index::search: spellCorrection['language_model']['field'] is required"],
            [
                ["field" => "body_lm", "size" => 1],
                \ValueError::class,
                "Index::search: unknown key 'size' in spellCorrection['language_model'], expected one of field, ",
            ],
            [
                ["field" => 3],
                \TypeError::class,
                "Index::search: spellCorrection['language_model']['field'] must be a string, got a value of type Long",
            ],
            [
                ["field" => "body_lm", "gram_size" => -1],
                \ValueError::class,
                "Index::search: spellCorrection['language_model']['gram_size'] must be at least 0, got -1",
            ],
            [
                ["field" => "body_lm", "max_errors" => "1"],
                \TypeError::class,
                "Index::search: spellCorrection['language_model']['max_errors'] must be a float or an int",
            ],
            [
                ["field" => "body_lm", "smoothing" => []],
                \ValueError::class,
                "Index::search: spellCorrection['language_model']['smoothing'] must have exactly one of",
            ],
            [
                ["field" => "body_lm", "smoothing" => ["laplace" => ["beta" => 1]]],
                \ValueError::class,
                "Index::search: unknown key 'beta' in spellCorrection['language_model']['smoothing']['laplace']",
            ],
            // The engine checks the values.
            [["field" => "nope"], \ValueError::class, "language_model.field: unknown field 'nope'"],
            [["field" => "body_lm", "separator" => ""], \ValueError::class, "language_model.separator"],
            [["field" => "body_lm", "gram_size" => 0], \ValueError::class, "language_model.gram_size"],
            [["field" => "body_lm", "max_errors" => 0], \ValueError::class, "language_model.max_errors"],
            [
                ["field" => "body_lm", "confidence" => -1],
                \ValueError::class,
                "language_model.confidence must be finite and 0 or more",
            ],
            [
                ["field" => "body_lm", "real_word_error_likelihood" => 0],
                \ValueError::class,
                "language_model.real_word_error_likelihood",
            ],
            [
                ["field" => "body_lm", "smoothing" => ["laplace" => ["alpha" => 0]]],
                \ValueError::class,
                "language_model.smoothing: alpha must be finite and above 0",
            ],
            [
                ["field" => "body_lm", "smoothing" => ["stupid_backoff" => ["discount" => 0]]],
                \ValueError::class,
                "language_model.smoothing: discount must be finite and above 0",
            ],
            [
                [
                    "field" => "body_lm",
                    "smoothing" => ["linear_interpolation" => [
                        "trigram_lambda" => 0.5, "bigram_lambda" => 0.5, "unigram_lambda" => 0.5,
                    ]],
                ],
                \ValueError::class,
                "language_model.smoothing: the lambdas must sum to 1",
            ],
        ];
        foreach ($cases as [$model, $class, $message]) {
            $e = $this->thrown(fn () => $this->modeledCollations($idx, $model));
            $label = var_export($model, true);
            $this->assertInstanceOf($class, $e, $label);
            $this->assertStringContainsString($message, $e->getMessage(), $label);
        }
    }
}
