from pydantic import BaseModel, Field
from typing import List, Optional


class CompletionRequest(BaseModel):
    context: str = Field(..., description="代码上下文")
    max_length: Optional[int] = Field(50, description="生成的最大token数")
    temperature: Optional[float] = Field(0.7, description="采样温度")
    top_p: Optional[float] = Field(0.9, description="核采样参数")
    top_k: Optional[int] = Field(50, description="top-k采样参数")
    num_return_sequences: Optional[int] = Field(1, description="返回的补全数量")
    language: Optional[str] = Field("python", description="编程语言")
    use_context_aware: Optional[bool] = Field(True, description="是否启用上下文感知")
    project_path: Optional[str] = Field(None, description="项目路径，用于上下文感知")


class CompletionResponse(BaseModel):
    completions: List[str]
    from_cache: bool
    token_count: int
    context_snippets_used: Optional[List[str]] = None


class VocabRequest(BaseModel):
    language: str
    keyword: Optional[str] = None
    keywords: Optional[List[str]] = None


class VocabResponse(BaseModel):
    success: bool
    message: str
    keywords: Optional[List[str]] = None


class CacheStatsResponse(BaseModel):
    hits: int
    misses: int
    total_requests: int
    hit_rate: float
    cache_size: int
    max_size: int


class LanguageListResponse(BaseModel):
    languages: List[str]


class ProjectIndexRequest(BaseModel):
    project_path: str = Field(..., description="项目根目录路径")
    force_reindex: Optional[bool] = Field(False, description="是否强制重新索引")


class ProjectIndexResponse(BaseModel):
    success: bool
    message: str
    project_path: Optional[str] = None
    file_count: Optional[int] = None
    snippet_count: Optional[int] = None


class ContextSearchRequest(BaseModel):
    project_path: str = Field(..., description="项目根目录路径")
    query: str = Field(..., description="搜索查询")
    language: Optional[str] = Field(None, description="编程语言过滤")
    top_k: Optional[int] = Field(5, description="返回的结果数量")


class ContextSnippet(BaseModel):
    file_path: str
    rel_path: str
    line_start: int
    line_end: int
    snippet_type: str
    symbol_name: Optional[str]
    language: str
    score: float
    match_reasons: List[str]
    content_preview: str


class ContextSearchResponse(BaseModel):
    success: bool
    snippets: List[ContextSnippet]
    total_found: int


class ProjectListResponse(BaseModel):
    projects: List[str]


class ProjectRemoveRequest(BaseModel):
    project_path: str = Field(..., description="项目根目录路径")

