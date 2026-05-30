import re
import math
import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from pathlib import Path

from file_indexer import CodeSnippet, FileIndex


@dataclass
class ScoredSnippet:
    snippet: CodeSnippet
    score: float
    match_reasons: List[str] = field(default_factory=list)
    highlighted_content: Optional[str] = None


class RelevanceScorer:
    STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "is", "are", "was", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "must", "shall",
        "can", "need", "dare", "ought", "used", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "under", "again",
        "further", "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "each", "few", "more", "most", "other", "some", "such",
        "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "just", "also", "now", "get", "got", "if", "else", "elif", "return",
        "def", "class", "import", "from", "print", "let", "const", "var",
        "function", "this", "that", "new", "true", "false", "null", "undefined",
    }

    CODE_KEYWORDS = {
        "python": {
            "def", "class", "import", "from", "return", "if", "elif", "else",
            "for", "while", "try", "except", "finally", "with", "as", "lambda",
            "yield", "raise", "assert", "pass", "break", "continue", "in",
            "not", "and", "or", "is", "none", "true", "false", "self", "super",
            "async", "await", "global", "nonlocal", "del", "property",
        },
        "javascript": {
            "function", "const", "let", "var", "return", "if", "else", "for",
            "while", "do", "switch", "case", "break", "continue", "try",
            "catch", "finally", "throw", "new", "this", "class", "extends",
            "super", "import", "export", "default", "from", "as", "async",
            "await", "yield", "typeof", "instanceof", "null", "undefined",
            "true", "false", "typeof", "delete", "void",
        },
        "java": {
            "public", "private", "protected", "class", "interface", "extends",
            "implements", "return", "if", "else", "for", "while", "do",
            "switch", "case", "break", "continue", "try", "catch", "finally",
            "throw", "throws", "new", "this", "super", "import", "package",
            "static", "final", "void", "null", "true", "false", "instanceof",
        },
    }

    def __init__(self):
        self.idf_cache: Dict[str, Dict[str, float]] = {}

    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^\w\s_]", " ", text)
        tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text)
        tokens = [t for t in tokens if t not in self.STOPWORDS and len(t) > 1]
        return tokens

    def extract_camel_case_parts(self, identifier: str) -> List[str]:
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)", identifier)
        return [p.lower() for p in parts if len(p) > 1]

    def extract_snake_case_parts(self, identifier: str) -> List[str]:
        return [p.lower() for p in identifier.split("_") if len(p) > 1]

    def extract_identifier_tokens(self, text: str) -> List[str]:
        identifiers = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text)
        tokens = []
        for ident in identifiers:
            if ident.lower() in self.STOPWORDS:
                continue
            tokens.append(ident.lower())
            tokens.extend(self.extract_camel_case_parts(ident))
            tokens.extend(self.extract_snake_case_parts(ident))
        return tokens

    def compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        counter = Counter(tokens)
        max_count = max(counter.values())
        return {term: count / max_count for term, count in counter.items()}

    def compute_idf(self, all_docs: Dict[str, List[str]]) -> Dict[str, float]:
        idf = {}
        num_docs = len(all_docs)
        
        for doc_tokens in all_docs.values():
            unique_terms = set(doc_tokens)
            for term in unique_terms:
                idf[term] = idf.get(term, 0) + 1
        
        return {term: math.log(num_docs / (count + 1)) + 1 for term, count in idf.items()}

    def compute_tfidf(self, tf: Dict[str, float], idf: Dict[str, float]) -> Dict[str, float]:
        return {term: tf_val * idf.get(term, 1) for term, tf_val in tf.items()}

    def cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        terms = set(vec1.keys()) & set(vec2.keys())
        if not terms:
            return 0.0
        
        dot_product = sum(vec1[term] * vec2[term] for term in terms)
        
        norm1 = math.sqrt(sum(v * v for v in vec1.values()))
        norm2 = math.sqrt(sum(v * v for v in vec2.values()))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)

    def bm25_score(
        self, query_tokens: List[str], doc_tokens: List[str],
        idf: Dict[str, float], avg_doc_len: float,
        k1: float = 1.5, b: float = 0.75
    ) -> float:
        score = 0.0
        doc_len = len(doc_tokens)
        doc_counter = Counter(doc_tokens)
        
        for term in set(query_tokens):
            if term not in idf:
                continue
                
            tf = doc_counter.get(term, 0)
            term_idf = idf[term]
            
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
            
            score += term_idf * numerator / denominator
        
        return score

    def symbol_match_score(self, query_text: str, snippet: CodeSnippet) -> Tuple[float, List[str]]:
        score = 0.0
        reasons = []
        
        query_tokens = self.extract_identifier_tokens(query_text)
        query_token_set = set(query_tokens)
        
        if snippet.symbol_name:
            symbol_tokens = set(self.extract_identifier_tokens(snippet.symbol_name))
            overlap = query_token_set & symbol_tokens
            if overlap:
                score += len(overlap) * 2.0
                reasons.append(f"符号名匹配: {', '.join(overlap)}")
        
        if snippet.snippet_type == "function":
            content_tokens = set(self.extract_identifier_tokens(snippet.content))
            overlap = query_token_set & content_tokens
            if overlap:
                score += len(overlap) * 0.5
                reasons.append(f"函数内容匹配: {len(overlap)} 个词")
        
        return score, reasons

    def file_path_match_score(self, query_text: str, snippet: CodeSnippet) -> Tuple[float, List[str]]:
        score = 0.0
        reasons = []
        
        query_tokens = set(self.extract_identifier_tokens(query_text))
        path_tokens = set(self.extract_identifier_tokens(snippet.rel_path))
        
        overlap = query_tokens & path_tokens
        if overlap:
            score += len(overlap) * 1.5
            reasons.append(f"路径匹配: {', '.join(overlap)}")
        
        return score, reasons

    def language_bonus(self, query_language: str, snippet_language: str) -> Tuple[float, List[str]]:
        if query_language and query_language == snippet_language:
            return 0.5, ["语言匹配"]
        return 0.0, []

    def find_relevant_snippets(
        self,
        index: FileIndex,
        query_text: str,
        query_language: Optional[str] = None,
        top_k: int = 5,
        use_bm25: bool = True,
    ) -> List[ScoredSnippet]:
        if not index or not index.snippets:
            return []

        all_docs: Dict[str, List[str]] = {}
        snippet_map: Dict[str, CodeSnippet] = {}
        
        for snippet_id, snippet in index.snippets.items():
            tokens = self.tokenize(snippet.content)
            tokens.extend(self.extract_identifier_tokens(snippet.content))
            all_docs[snippet_id] = tokens
            snippet_map[snippet_id] = snippet

        idf = self.compute_idf(all_docs)
        avg_doc_len = sum(len(tokens) for tokens in all_docs.values()) / len(all_docs) if all_docs else 0

        query_tokens = self.tokenize(query_text)
        query_tokens.extend(self.extract_identifier_tokens(query_text))
        query_tf = self.compute_tf(query_tokens)
        query_tfidf = self.compute_tfidf(query_tf, idf)

        scored_snippets: List[ScoredSnippet] = []
        
        for snippet_id, snippet in snippet_map.items():
            doc_tokens = all_docs[snippet_id]
            
            if use_bm25:
                base_score = self.bm25_score(query_tokens, doc_tokens, idf, avg_doc_len)
            else:
                doc_tf = self.compute_tf(doc_tokens)
                doc_tfidf = self.compute_tfidf(doc_tf, idf)
                base_score = self.cosine_similarity(query_tfidf, doc_tfidf)
            
            all_reasons = []
            
            symbol_score, symbol_reasons = self.symbol_match_score(query_text, snippet)
            base_score += symbol_score
            all_reasons.extend(symbol_reasons)
            
            path_score, path_reasons = self.file_path_match_score(query_text, snippet)
            base_score += path_score
            all_reasons.extend(path_reasons)
            
            lang_score, lang_reasons = self.language_bonus(query_language or "", snippet.language)
            base_score += lang_score
            all_reasons.extend(lang_reasons)
            
            if snippet.snippet_type == "function":
                base_score *= 1.2
            elif snippet.snippet_type == "class":
                base_score *= 1.1
            
            if base_score > 0.01:
                scored = ScoredSnippet(
                    snippet=snippet,
                    score=base_score,
                    match_reasons=all_reasons,
                )
                scored_snippets.append(scored)

        scored_snippets.sort(key=lambda x: x.score, reverse=True)
        
        seen_files = set()
        unique_results: List[ScoredSnippet] = []
        for scored in scored_snippets:
            if scored.snippet.rel_path not in seen_files or len(unique_results) < top_k // 2:
                unique_results.append(scored)
                seen_files.add(scored.snippet.rel_path)
                if len(unique_results) >= top_k:
                    break

        return unique_results

    def build_context_prompt(
        self,
        relevant_snippets: List[ScoredSnippet],
        max_context_chars: int = 2000,
    ) -> str:
        if not relevant_snippets:
            return ""
        
        context_parts = ["\n// 相关代码片段:"]
        current_length = len(context_parts[0])
        
        for i, scored in enumerate(relevant_snippets, 1):
            snippet = scored.snippet
            header = f"\n// --- [{i}] {snippet.rel_path} (lines {snippet.line_start}-{snippet.line_end})"
            if snippet.symbol_name:
                header += f" - {snippet.snippet_type} {snippet.symbol_name}"
            header += " ---"
            
            snippet_content = snippet.content
            if len(snippet_content) > 500:
                snippet_content = snippet_content[:500] + "\n// ... (truncated)"
            
            full_entry = header + "\n" + snippet_content + "\n"
            
            if current_length + len(full_entry) > max_context_chars:
                break
            
            context_parts.append(full_entry)
            current_length += len(full_entry)
        
        context_parts.append("//\n")
        return "".join(context_parts)
