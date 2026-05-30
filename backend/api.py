from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from model_service import ModelService
from vocab_manager import VocabManager
from cache_layer import CacheLayer
from file_indexer import FileIndexer
from context_aware import RelevanceScorer
from schemas import (
    CompletionRequest,
    CompletionResponse,
    VocabRequest,
    VocabResponse,
    CacheStatsResponse,
    LanguageListResponse,
    ProjectIndexRequest,
    ProjectIndexResponse,
    ContextSearchRequest,
    ContextSearchResponse,
    ContextSnippet,
    ProjectListResponse,
    ProjectRemoveRequest,
)

app = FastAPI(title="Code Completion API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_service = ModelService(model_name="distilgpt2")
vocab_manager = VocabManager()
cache_layer = CacheLayer(max_size=1000)
file_indexer = FileIndexer()
relevance_scorer = RelevanceScorer()


@app.post("/api/completions", response_model=CompletionResponse)
async def get_completions(request: CompletionRequest):
    cache_key = {
        "max_length": request.max_length,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "num_return_sequences": request.num_return_sequences,
        "language": request.language,
        "use_context_aware": request.use_context_aware,
        "project_path": request.project_path,
    }

    context_snippets_used = None
    augmented_context = request.context

    if request.use_context_aware and request.project_path:
        index = file_indexer.get_index(request.project_path)
        if index:
            relevant_snippets = relevance_scorer.find_relevant_snippets(
                index=index,
                query_text=request.context,
                query_language=request.language,
                top_k=3,
            )
            if relevant_snippets:
                context_prompt = relevance_scorer.build_context_prompt(relevant_snippets)
                augmented_context = context_prompt + request.context
                context_snippets_used = [
                    f"{s.snippet.rel_path}:{s.snippet.symbol_name or s.snippet.snippet_type}"
                    for s in relevant_snippets
                ]

    cached_result = cache_layer.get(request.context, **cache_key)
    if cached_result is not None:
        return CompletionResponse(
            completions=cached_result,
            from_cache=True,
            token_count=model_service.get_token_count(augmented_context),
            context_snippets_used=context_snippets_used,
        )

    completions = model_service.generate_completion(
        context=augmented_context,
        max_length=request.max_length,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        num_return_sequences=request.num_return_sequences,
    )

    cache_layer.set(request.context, completions, **cache_key)

    return CompletionResponse(
        completions=completions,
        from_cache=False,
        token_count=model_service.get_token_count(augmented_context),
        context_snippets_used=context_snippets_used,
    )


@app.post("/api/project/index", response_model=ProjectIndexResponse)
async def index_project(request: ProjectIndexRequest):
    if not os.path.exists(request.project_path):
        raise HTTPException(status_code=400, detail=f"Path not found: {request.project_path}")
    
    if not os.path.isdir(request.project_path):
        raise HTTPException(status_code=400, detail="Path must be a directory")

    try:
        index = file_indexer.index_project(request.project_path, force_reindex=request.force_reindex)
        return ProjectIndexResponse(
            success=True,
            message=f"Indexed {index.file_count} files with {index.get_snippet_count()} snippets",
            project_path=index.project_path,
            file_count=index.file_count,
            snippet_count=index.get_snippet_count(),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


@app.post("/api/project/remove")
async def remove_project(request: ProjectRemoveRequest):
    success = file_indexer.remove_index(request.project_path)
    if success:
        return {"success": True, "message": f"Removed index for {request.project_path}"}
    return {"success": False, "message": f"No index found for {request.project_path}"}


@app.get("/api/projects", response_model=ProjectListResponse)
async def list_projects():
    return ProjectListResponse(projects=file_indexer.list_indexed_projects())


@app.post("/api/context/search", response_model=ContextSearchResponse)
async def search_context(request: ContextSearchRequest):
    index = file_indexer.get_index(request.project_path)
    if not index:
        raise HTTPException(status_code=404, detail=f"No index found for {request.project_path}")

    relevant_snippets = relevance_scorer.find_relevant_snippets(
        index=index,
        query_text=request.query,
        query_language=request.language,
        top_k=request.top_k,
    )

    snippets = []
    for scored in relevant_snippets:
        snippet = scored.snippet
        preview = snippet.content[:200] + ("..." if len(snippet.content) > 200 else "")
        snippets.append(
            ContextSnippet(
                file_path=snippet.file_path,
                rel_path=snippet.rel_path,
                line_start=snippet.line_start,
                line_end=snippet.line_end,
                snippet_type=snippet.snippet_type,
                symbol_name=snippet.symbol_name,
                language=snippet.language,
                score=round(scored.score, 4),
                match_reasons=scored.match_reasons,
                content_preview=preview,
            )
        )

    return ContextSearchResponse(
        success=True,
        snippets=snippets,
        total_found=len(snippets),
    )


@app.get("/api/vocab/{language}", response_model=VocabResponse)
async def get_vocab(language: str):
    keywords = vocab_manager.get_vocab(language)
    return VocabResponse(
        success=True,
        message=f"Retrieved {len(keywords)} keywords for {language}",
        keywords=keywords
    )


@app.post("/api/vocab/add", response_model=VocabResponse)
async def add_keyword(request: VocabRequest):
    if not request.keyword:
        raise HTTPException(status_code=400, detail="keyword is required")
    
    success = vocab_manager.add_keyword(request.language, request.keyword)
    if success:
        return VocabResponse(
            success=True,
            message=f"Added keyword '{request.keyword}' to {request.language}",
            keywords=vocab_manager.get_vocab(request.language)
        )
    return VocabResponse(
        success=False,
        message=f"Keyword '{request.keyword}' already exists in {request.language}",
        keywords=vocab_manager.get_vocab(request.language)
    )


@app.post("/api/vocab/remove", response_model=VocabResponse)
async def remove_keyword(request: VocabRequest):
    if not request.keyword:
        raise HTTPException(status_code=400, detail="keyword is required")
    
    success = vocab_manager.remove_keyword(request.language, request.keyword)
    if success:
        return VocabResponse(
            success=True,
            message=f"Removed keyword '{request.keyword}' from {request.language}",
            keywords=vocab_manager.get_vocab(request.language)
        )
    return VocabResponse(
        success=False,
        message=f"Keyword '{request.keyword}' not found in {request.language}",
        keywords=vocab_manager.get_vocab(request.language)
    )


@app.get("/api/languages", response_model=LanguageListResponse)
async def list_languages():
    return LanguageListResponse(languages=vocab_manager.list_languages())


@app.post("/api/languages/create", response_model=VocabResponse)
async def create_language(request: VocabRequest):
    success = vocab_manager.create_language(request.language, request.keywords)
    if success:
        return VocabResponse(
            success=True,
            message=f"Created language '{request.language}'",
            keywords=vocab_manager.get_vocab(request.language)
        )
    return VocabResponse(
        success=False,
        message=f"Language '{request.language}' already exists"
    )


@app.delete("/api/languages/{language}", response_model=VocabResponse)
async def delete_language(language: str):
    success = vocab_manager.delete_language(language)
    if success:
        return VocabResponse(
            success=True,
            message=f"Deleted language '{language}'"
        )
    return VocabResponse(
        success=False,
        message=f"Language '{language}' not found"
    )


@app.get("/api/cache/stats", response_model=CacheStatsResponse)
async def get_cache_stats():
    return cache_layer.get_stats()


@app.post("/api/cache/clear")
async def clear_cache():
    cache_layer.clear()
    return {"success": True, "message": "Cache cleared"}


@app.get("/api/health")
async def health_check():
    return {"status": "healthy", "model": model_service.model_name}


@app.get("/")
async def root():
    frontend_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "index.html")
    if os.path.exists(frontend_path):
        return FileResponse(frontend_path)
    return {"message": "Code Completion API is running. Frontend not found."}
