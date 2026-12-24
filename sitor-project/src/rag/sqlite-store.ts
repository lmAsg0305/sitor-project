import Database from 'better-sqlite3';
import * as sqliteVec from 'sqlite-vec';
import type { Chunk } from './chunker.js';
import type { StoredChunk } from './store.js';
import { DIMS, embed, type EmbeddingFn } from './embedder.js';
import { mmrSelect, type SearchResult } from './search.js';
import { chunkDocument } from './chunker.js';

const segmenter = new Intl.Segmenter('zh', { granularity: 'word' });
function terms(text: string): string[] {
  return Array.from(segmenter.segment(text)).filter(s => s.isWordLike).map(s => s.segment);
}

export class SqliteVectorStore {
  private db: Database.Database;

  constructor(dbPath: string = 'knowledge.db', private model = 'mock-v1') {
    this.db = new Database(dbPath);
    sqliteVec.load(this.db);       // 加载向量搜索扩展
    this.createTables();
  }

  private createTables() {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        source TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        embedding TEXT NOT NULL,
        model TEXT NOT NULL DEFAULT 'text-embedding-v3',
        updated_at INTEGER NOT NULL
      );

    `);
    // The original (unversioned) indexes used L2 and unsegmented text.
    // Rebuild derived data once, keeping the original chunks and embeddings.
    if (this.db.pragma('user_version', { simple: true }) === 0) this.db.transaction(() => {
      this.db.exec(`
      DROP TABLE IF EXISTS chunks_vec;
      DROP TABLE IF EXISTS chunks_fts;
      CREATE VIRTUAL TABLE chunks_vec USING vec0(
        id TEXT PRIMARY KEY,
        embedding FLOAT[${DIMS}] distance_metric=cosine
      );

      CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        text, id UNINDEXED, source UNINDEXED
      );
      `);
      this.db.function('rag_terms', (text: string) => terms(text).join(' '));
      this.db.exec(`
        INSERT INTO chunks_vec(id, embedding) SELECT id, vec_f32(embedding) FROM chunks;
        INSERT INTO chunks_fts(id, text, source) SELECT id, rag_terms(text), source FROM chunks;
        UPDATE chunks SET model = 'legacy';
        PRAGMA user_version = 1;
      `);
    })();
  }

  private write(chunk: Chunk, embedding: number[]): void {
    const now = Date.now();
    // 三表联动写入
    this.db.prepare(`INSERT OR REPLACE INTO chunks
      (id, text, source, chunk_index, embedding, updated_at, model)
      VALUES (?, ?, ?, ?, ?, ?, ?)`)
      .run(chunk.id, chunk.text, chunk.source, chunk.index,
           JSON.stringify(embedding), now, this.model);

    this.db.prepare('DELETE FROM chunks_vec WHERE id = ?').run(chunk.id);
    this.db.prepare(`INSERT INTO chunks_vec (id, embedding)
      VALUES (?, ?)`)
      .run(chunk.id, Buffer.from(new Float32Array(embedding).buffer));

    this.db.prepare('DELETE FROM chunks_fts WHERE id = ?').run(chunk.id);
    this.db.prepare(`INSERT INTO chunks_fts (id, text, source)
      VALUES (?, ?, ?)`)
      .run(chunk.id, terms(chunk.text).join(' '), chunk.source);
  }

  add(chunk: Chunk, embedding: number[]): void {
    this.addBatch([{ chunk, embedding }]);
  }

  addBatch(items: Array<{ chunk: Chunk; embedding: number[] }>): void {
    const tx = this.db.transaction(() => {
      for (const { chunk, embedding } of items) this.write(chunk, embedding);
    });
    tx();  // 事务批量写入，比逐条快很多
  }

  async ingest(source: string, text: string, embedFn: EmbeddingFn): Promise<number> {
    const chunks = chunkDocument(source, text);
    const previous = this.db.prepare(
      'SELECT text, model FROM chunks WHERE source = ? ORDER BY chunk_index',
    ).all(source) as { text: string; model: string }[];
    if (previous.length === chunks.length && chunks.every((c, i) =>
      previous[i].text === c.text && previous[i].model === this.model)) return chunks.length;
    const vectors = await embed(embedFn, chunks.map(c => c.text));
    this.db.transaction(() => {
      // A shortened or emptied document must not leave old hits behind.
      this.db.prepare('DELETE FROM chunks_vec WHERE id IN (SELECT id FROM chunks WHERE source = ?)').run(source);
      this.db.prepare('DELETE FROM chunks_fts WHERE source = ?').run(source);
      this.db.prepare('DELETE FROM chunks WHERE source = ?').run(source);
      chunks.forEach((chunk, i) => this.write(chunk, vectors[i]));
    })();
    return chunks.length;
  }

  vectorSearch(queryEmbedding: number[], topK: number): Array<{ chunk: StoredChunk; score: number }> {
    const buf = Buffer.from(new Float32Array(queryEmbedding).buffer);
    const rows = this.db.prepare(`
      SELECT v.id, v.distance, c.text, c.source, c.chunk_index, c.embedding
      FROM chunks_vec v
      JOIN chunks c ON c.id = v.id
      WHERE v.embedding MATCH ? AND v.k = ?
      ORDER BY v.distance
    `).all(buf, topK) as any[];

    return rows.map(r => ({
      chunk: {
        id: r.id, text: r.text, source: r.source,
        index: r.chunk_index,
        tokenEstimate: Math.ceil(r.text.length / 4),
        embedding: JSON.parse(r.embedding),
        addedAt: 0,
      },
      score: 1 - r.distance,  // cosine distance → similarity
    }));
  }

  keywordSearch(query: string, topK: number): Array<{ chunk: StoredChunk; score: number }> {
    const match = [...new Set(terms(query))].map(t => `"${t.replaceAll('"', '""')}"`).join(' OR ');
    if (!match) return [];
    const rows = this.db.prepare(`
      SELECT f.id, bm25(chunks_fts) AS rank, c.text, c.source, c.chunk_index, c.embedding
      FROM chunks_fts f
      JOIN chunks c ON c.id = f.id
      WHERE chunks_fts MATCH ?
      ORDER BY rank
      LIMIT ?
    `).all(match, topK) as any[];

    return rows.map(r => ({
      chunk: {
        id: r.id, text: r.text, source: r.source,
        index: r.chunk_index,
        tokenEstimate: Math.ceil(r.text.length / 4),
        embedding: JSON.parse(r.embedding),
        addedAt: 0,
      },
      score: r.rank < 0 ? -r.rank / (1 - r.rank) : 1 / (1 + r.rank),
    }));
  }

  size(): number {
    return (this.db.prepare('SELECT COUNT(*) as n FROM chunks').get() as any).n;
  }

  clear(): void {
    this.db.transaction(() => this.db.exec('DELETE FROM chunks; DELETE FROM chunks_vec; DELETE FROM chunks_fts;'))();
  }

  close(): void { this.db.close(); }

  sources(): string[] {
    return (this.db.prepare('SELECT DISTINCT source FROM chunks').all() as any[]).map(r => r.source);
  }

  // 混合搜索：直接在 SQLite 层完成向量 + 关键词双路检索
  async hybridSearch(
    embedFn: EmbeddingFn,
    query: string,
    topK: number = 5,
  ): Promise<SearchResult[]> {
    if (!terms(query).length || !Number.isSafeInteger(topK) || topK < 1) return [];
    const candidateCount = Math.min(topK * 4, this.size(), 4096);
    if (candidateCount === 0) return [];

    const [queryVec] = await embed(embedFn, [query]);

    // 路径 1: sqlite-vec 向量搜索
    const vectorResults = this.vectorSearch(queryVec, candidateCount);

    // 路径 2: FTS5 关键词搜索
    const keywordResults = this.keywordSearch(query, candidateCount);

    // 归一化 + 加权合并
    const vecScores = normalizeMinMax(vectorResults.map(r => r.score));
    const kwScores = normalizeMinMax(keywordResults.map(r => r.score));

    const candidates = new Map<string, SearchResult>();
    for (let i = 0; i < vectorResults.length; i++) {
      const id = vectorResults[i].chunk.id;
      candidates.set(id, {
        chunk: vectorResults[i].chunk,
        score: vecScores[i] * 0.7,
        vectorScore: vecScores[i],
        keywordScore: 0,
      });
    }
    for (let i = 0; i < keywordResults.length; i++) {
      const id = keywordResults[i].chunk.id;
      const existing = candidates.get(id);
      if (existing) {
        existing.keywordScore = kwScores[i];
        existing.score += kwScores[i] * 0.3;
      } else {
        candidates.set(id, {
          chunk: keywordResults[i].chunk,
          score: kwScores[i] * 0.3,
          vectorScore: 0,
          keywordScore: kwScores[i],
        });
      }
    }

    const sorted = [...candidates.values()]
      .sort((a, b) => b.score - a.score);

    // MMR deduplication
    return mmrSelect(sorted, topK);
  }
}

function normalizeMinMax(scores: number[]): number[] {
  if (scores.length === 0) return [];
  const min = Math.min(...scores);
  const max = Math.max(...scores);
  if (min === max) return scores.map(() => 1);
  const range = max - min;
  return scores.map(s => (s - min) / range);
}
