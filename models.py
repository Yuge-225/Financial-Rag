from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel


class FilingMetadata(BaseModel):
    """
    层1输出：SEC 10-K 文件的身份信息，贯穿整个系统所有层。

    这是整个 pipeline 的数据源头。层1创建后，
    ParsedElement、Chunk、RetrievedContext 都完整携带此对象，
    直到层7评估结束。任何层需要知道"这条数据来自哪里"，
    都从这个对象取，不允许单独存 ticker 或 fiscal_year 副本。
    """

    ticker: str
    # 股票代码，用户输入和元数据过滤的入口
    # 示例："AAPL"

    company_name: str
    # 公司全称，从 EDGAR API 返回
    # 示例："Apple Inc."

    cik: str
    # SEC EDGAR 系统的唯一永久标识符，用于访问 EDGAR API
    # ticker 可能变更（如 FB → META），CIK 永远不变
    # 示例："0000320193"

    fiscal_year: int
    # 财年，用整数而非日期范围，消除跨公司财年对齐的歧义
    # 苹果财年结束于9月，微软结束于6月，统一用整数表示"该公司的X财年"
    # 示例：2024

    filing_date: date
    # SEC 收到文件的日期，不是财年结束日期
    # 苹果 2024 财年（9月结束）在 2024-11-01 提交
    # 示例：date(2024, 11, 1)

    file_path: Path
    # 文件在本地磁盘的存储路径，层2用此路径打开文件
    # 示例：Path("./data/raw/AAPL/2024/10-K.html")

    file_hash: str
    # 文件内容的 SHA256 哈希值，下载完成后计算，用于验证文件完整性
    # 任何一个字节的差异都会产生完全不同的 hash
    # 示例："a3f9c2d8e1b4f7a9c2d5e8f1b4a7c0d3e6f9b2a5c8d1e4f7a0b3c6d9e2f5a8b1"


class ParsedElement(BaseModel):
    """
    层2输出：从 HTML 文件中解析出的单个结构化元素。

    一份 10-K 文件经层2处理后，产出几百到几千个 ParsedElement。
    层3接收此列表后，title 类型用于识别章节边界（不进向量库），
    text 和 table 类型被切分为 Chunk。
    """

    element_type: Literal["text", "table", "title"]
    # 元素类型，决定层3的分块策略
    # text：段落正文，按语义边界切割
    # table：财务表格，整张不切割，转为 Markdown 格式
    # title：章节标题（如 "Item 7."），用于更新 item_section 状态机，不进向量库

    item_section: str
    # 该元素所属的 10-K 章节，由层2的状态机追踪
    # 遇到新的 title 元素时更新，后续所有元素继承当前章节标签
    # 示例："Item 7"、"Item 8"、"Item 1A"

    content: str
    # 元素的实际文字内容
    # text/title 类型：原始段落文字
    # table 类型：转换为 Markdown 格式的表格，保留行列语义关系
    # 示例（table）："| | 2024 | 2023 |\n|---|---|---|\n| Net income | $93,736M | $96,995M |"

    page_number: int
    # EDGAR HTML filings have no physical page markers (no <hr>, no page-break CSS).
    # This field stores the element's sequential index in the document (1-based).
    # It is used for relative position only and does not represent a real page number.
    # Source tracing relies on item_section + chunk_id, not this field.
    # Example: 47 (the 47th parsed element in the document)

    filing: FilingMetadata
    # 完整的来源信息，从层1原封不动传入
    # 不允许只存 ticker 或 fiscal_year，必须携带完整对象


class Chunk(BaseModel):
    """
    层3输出：可被向量化和检索的最小语义单元。

    这是整个系统信息最完整的数据单元：
    同时知道"我是谁"（chunk_id）、"我说了什么"（content）、
    "我来自哪里"（filing）、"我在文档的什么位置"（item_section, page）。
    层4将此对象写入向量库，层5检索后返回，层6/7消费。
    """

    chunk_id: str
    # 全局唯一且有业务含义的标识符，格式：{TICKER}_{YEAR}_{ITEM}_{PAGE}_{SEQ}
    # 直接从 ID 可读出来源信息，不使用随机 UUID
    # 示例："AAPL_2024_item7_p034_023"

    content: str
    # chunk 的实际文字内容，将被向量化存入向量库
    # child chunk：约 200 字符，用于精确检索
    # parent chunk：约 800 字符，检索命中后返回给 LLM

    chunk_type: Literal["text", "table"]
    # chunk 类型，title 类型的 ParsedElement 不生成 Chunk
    # table 类型的 chunk 保证整张表格不被切割

    item_section: str
    # 所属 10-K 章节，从 ParsedElement 直接继承
    # 层5检索时用于元数据过滤
    # 示例："Item 7"

    page_start: int
    # chunk 起始页码，用于生成 chunk_id 和 Citation
    # 示例：34

    page_end: int
    # chunk 结束页码，跨页内容时与 page_start 不同
    # 约束：page_end >= page_start
    # 示例：35

    parent_chunk_id: Optional[str]
    # 父子检索架构：child chunk 存此字段指向对应的 parent chunk
    # parent chunk 此字段为 None
    # 层5检索命中 child 后，通过此字段取出完整的 parent 给 LLM
    # 示例："AAPL_2024_item7_p034_020"

    filing: FilingMetadata
    # 完整的来源信息，从 ParsedElement 原封不动传入
    # 层4写入向量库时，此对象的字段被展开为扁平的 metadata


class Citation(BaseModel):
    """
    层6输出的一部分：答案中每个财务数字的来源溯源信息。

    金融场景不允许无来源的数字。每个出现在 answer 中的财务数字，
    必须在 citations 列表中有对应条目，指向原始文档的具体位置。
    层7的数值幻觉检测通过此对象验证答案数字是否有原文出处。
    """

    chunk_id: str
    # 来源 chunk 的 ID，可追溯到具体的文档片段
    # 示例："AAPL_2024_item8_p052_003"

    ticker: str
    # 来源公司的股票代码，防止跨公司数据混用
    # 示例："AAPL"

    fiscal_year: int
    # 来源财年，防止跨年数据混用
    # 示例：2024

    item_section: str
    # 来源章节，帮助用户定位原文位置
    # 示例："Item 8"

    page: int
    # In HTML filings, this field holds the sequential index of the source ParsedElement,
    # not a physical page number. Primary citation tracing is via item_section + chunk_id.
    # Do not display this to users as "page X" — there are no physical pages in EDGAR HTML.
    # Example: 47

    quote: str
    # 原文片段，不超过 100 字符，用于层7数值幻觉检测
    # answer 中的数字必须能在某个 citation 的 quote 中找到出处
    # 示例："Net income: $93,736 million"


class RetrievedContext(BaseModel):
    """
    层5输出：检索到的单个 chunk 及其相关性分数。

    层5返回 List[RetrievedContext]，必须是对象列表，不是格式化字符串。
    层6用 chunk.content 构建 LLM 的 context，
    层7用 retrieved_contexts 评估 Faithfulness，
    两者必须看到完全相同的检索结果，不允许层7另起炉灶重新检索。
    """

    chunk: Chunk
    # 检索到的完整 Chunk 对象，包含内容和所有 metadata

    relevance_score: float
    # 第一阶段向量检索的余弦相似度分数
    # 范围：0.0 - 1.0，越高越相关
    # 示例：0.87

    rerank_score: Optional[float]
    # 第二阶段 BGE-Reranker 的精排分数
    # None 表示该 chunk 未经过 Reranker（不应出现在最终结果中）
    # rerank_score 的排序可能与 relevance_score 不同，这是 Reranker 存在的意义
    # 示例：0.94


class RAGResponse(BaseModel):
    """
    层6输出：完整的问答响应，层7评估的直接输入。

    这是系统对用户查询的最终回答。has_answer=False 时，
    answer 必须是拒答声明，citations 必须为空列表，
    不允许在 context 中找不到答案时进行推断或使用训练知识补充。

    retrieved_contexts 必须保留在响应中，层7评估 Faithfulness 时
    直接从此字段取 context，不允许重新检索。
    """

    answer: str
    # LLM 生成的答案文本
    # has_answer=True 时：基于 retrieved_contexts 的具体回答
    # has_answer=False 时："根据现有文件无法回答此问题"

    citations: list[Citation]
    # 答案中每个财务数字的来源列表
    # has_answer=True 时：至少包含一个 Citation
    # has_answer=False 时：必须为空列表 []

    retrieved_contexts: list[RetrievedContext]
    # 层5检索到的原始 context，原封不动保留
    # 层7评估时从此字段取 context，不允许重新检索
    # 这是评估系统可信度的关键：评估和生成必须看到同一份 context

    has_answer: bool
    # 向量库中是否有足够信息回答此问题
    # False 时系统明确拒答，不推断，不幻觉

    confidence: Literal["high", "medium", "low"]
    # 答案置信度，基于 rerank_score 分布判断
    # high：top-1 rerank_score > 0.9，context 高度相关
    # medium：top-1 rerank_score 0.7-0.9，context 部分相关
    # low：top-1 rerank_score < 0.7，context 相关性存疑