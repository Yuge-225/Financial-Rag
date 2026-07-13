-- =================================================================================
-- 数据库架构初始化脚本 (SQLite 语法)
-- 目的: 追踪 10-K 文件的下载状态，支持断点续传与失败重试
-- =================================================================================

CREATE TABLE IF NOT EXISTS filing_status (
    -- 股票代码 (如: AAPL, TSLA)
    ticker TEXT NOT NULL,

    -- SEC 中央索引代码 (Central Index Key)，由 10 位数字组成的唯一识别码
    cik TEXT NOT NULL,

    -- 财年 (如: 2023)
    fiscal_year INTEGER NOT NULL,

    -- 当前下载状态
    -- pending: 等待中, downloading: 正在下载, done: 已完成, failed: 失败
    status TEXT DEFAULT 'pending' CHECK (status IN ('pending', 'downloading', 'done', 'failed')),

    -- 已重试次数，用于指数退避或限制最大尝试次数
    retry_count INTEGER DEFAULT 0,

    -- 文件在本地存储的绝对或相对路径
    file_path TEXT,

    -- 文件的 SHA256 哈希值，用于校验文件完整性
    file_hash TEXT,

    -- 失败时的错误详情或堆栈信息摘要
    error_msg TEXT,

    -- 最后一次状态更新的时间戳
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    -- 约束 1: 联合主键，确保同一个 Ticker 每年只有一条记录
    PRIMARY KEY (ticker, fiscal_year),

    -- 约束 2: 唯一性约束，确保同一个 CIK 每年只有一条记录
    UNIQUE (cik, fiscal_year)
);

-- 创建索引以加速状态查询（如：查询所有 'pending' 的任务）
CREATE INDEX IF NOT EXISTS idx_filing_status_status ON filing_status(status);


-- =================================================================================
-- Layer 2 解析状态表
-- 目的: 追踪每个 10-K 文件的解析状态，支持断点续跑与质量审查
-- 输出文件: data/parsed/{ticker}/{fiscal_year}/parsed_elements.json
-- =================================================================================

CREATE TABLE IF NOT EXISTS parsing_status (
    -- 股票代码，与 filing_status 保持一致
    ticker TEXT NOT NULL,

    -- 财年
    fiscal_year INTEGER NOT NULL,

    -- 当前解析状态
    -- pending: 等待解析, parsing: 正在解析, done: 已完成, failed: 失败
    status TEXT DEFAULT 'pending' CHECK (status IN ('pending', 'parsing', 'done', 'failed')),

    -- 解析质量，由三层降级策略决定
    -- high: unstructured 成功, medium: BeautifulSoup 降级, low: pypdf 兜底
    -- NULL 表示尚未解析
    quality TEXT CHECK (quality IN ('high', 'medium', 'low') OR quality IS NULL),

    -- 解析产出的 ParsedElement 数量，用于快速判断解析是否正常
    element_count INTEGER,

    -- 输出 JSON 文件的路径
    output_path TEXT,

    -- 失败时的错误详情
    error_msg TEXT,

    -- 解析完成时间
    parsed_at TIMESTAMP,

    -- 最后一次状态更新的时间戳
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    -- 联合主键，与 filing_status 保持一致
    PRIMARY KEY (ticker, fiscal_year),

    -- 外键约束：只有 filing_status 中存在的记录才能被解析
    FOREIGN KEY (ticker, fiscal_year) REFERENCES filing_status (ticker, fiscal_year)
);

-- 加速按状态查询（如：查询所有待解析任务）
CREATE INDEX IF NOT EXISTS idx_parsing_status_status ON parsing_status(status);

-- 加速按质量过滤（如：找出所有 quality=low 需要人工审查的文件）
CREATE INDEX IF NOT EXISTS idx_parsing_status_quality ON parsing_status(quality);


-- =================================================================================
-- Layer 3 chunking status table
-- Purpose: track chunking state per filing; supports resume and parameter logging
-- Output file: data/chunks/{ticker}/{fiscal_year}/chunks.json
-- =================================================================================

CREATE TABLE IF NOT EXISTS chunking_status (
    ticker TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,

    -- pending: waiting, chunking: in progress, done: complete, failed: error
    status TEXT DEFAULT 'pending' CHECK (status IN ('pending', 'chunking', 'done', 'failed')),

    -- chunk counts by type
    chunk_count INTEGER,
    parent_count INTEGER,
    child_count INTEGER,
    table_count INTEGER,

    -- chunk size parameters used for this run
    child_size INTEGER,
    parent_size INTEGER,

    output_path TEXT,
    error_msg TEXT,
    chunked_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (ticker, fiscal_year),
    FOREIGN KEY (ticker, fiscal_year) REFERENCES parsing_status (ticker, fiscal_year)
);

CREATE INDEX IF NOT EXISTS idx_chunking_status_status ON chunking_status(status);


-- =================================================================================
-- Layer 4 embedding status table
-- Purpose: track embedding state per filing; supports resume and collection logging
-- Vector store: data/chroma_db/ (ChromaDB persistent client)
-- =================================================================================

CREATE TABLE IF NOT EXISTS embedding_status (
    ticker TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,

    -- pending: waiting, embedding: in progress, done: complete, failed: error
    status TEXT DEFAULT 'pending' CHECK (status IN ('pending', 'embedding', 'done', 'failed')),

    -- ChromaDB collection this filing was embedded into (e.g. filings_tech)
    collection_name TEXT,

    -- embedding model identifier
    model_name TEXT,

    -- child chunks successfully embedded / total child chunks available
    embedded_count INTEGER,
    child_count INTEGER,

    error_msg TEXT,
    embedded_at TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    PRIMARY KEY (ticker, fiscal_year),
    FOREIGN KEY (ticker, fiscal_year) REFERENCES chunking_status (ticker, fiscal_year)
);

CREATE INDEX IF NOT EXISTS idx_embedding_status_status ON embedding_status(status);