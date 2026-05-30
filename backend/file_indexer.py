import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field


@dataclass
class CodeSnippet:
    file_path: str
    rel_path: str
    content: str
    language: str
    line_start: int
    line_end: int
    snippet_type: str = "file"
    symbol_name: Optional[str] = None
    last_modified: float = 0.0


@dataclass
class FileIndex:
    project_path: str
    snippets: Dict[str, CodeSnippet] = field(default_factory=dict)
    file_languages: Dict[str, str] = field(default_factory=dict)
    last_indexed: float = 0.0
    file_count: int = 0

    def get_snippet_count(self) -> int:
        return len(self.snippets)


class FileIndexer:
    LANGUAGE_EXTENSIONS = {
        "python": {".py", ".pyw", ".pyi"},
        "javascript": {".js", ".jsx", ".mjs", ".cjs"},
        "typescript": {".ts", ".tsx"},
        "java": {".java"},
        "cpp": {".cpp", ".cc", ".cxx", ".hpp", ".h", ".hh"},
        "c": {".c", ".h"},
        "go": {".go"},
        "rust": {".rs"},
        "ruby": {".rb"},
        "php": {".php"},
        "swift": {".swift"},
        "kotlin": {".kt", ".kts"},
        "scala": {".scala"},
        "html": {".html", ".htm"},
        "css": {".css", ".scss", ".sass", ".less"},
        "json": {".json"},
        "yaml": {".yaml", ".yml"},
        "markdown": {".md", ".markdown"},
        "sql": {".sql"},
        "shell": {".sh", ".bash", ".zsh"},
    }

    SKIP_DIRS = {
        "__pycache__", "node_modules", ".git", ".svn", ".hg",
        "venv", "env", ".venv", "virtualenv",
        "dist", "build", "target", "bin", "obj",
        ".next", ".nuxt", ".cache", ".idea", ".vscode",
        "vendor", "third_party", "third-party",
        ".terraform", ".serverless",
    }

    SKIP_FILE_PATTERNS = [
        r".*\.min\.(js|css)$",
        r".*\.bundle\.(js|css)$",
        r".*\.map$",
        r".*\.pyc$",
        r".*\.class$",
        r".*\.o$",
        r".*\.so$",
        r".*\.dll$",
        r".*\.dylib$",
        r".*\.exe$",
        r".*\.jar$",
        r".*\.war$",
        r".*\.ear$",
    ]

    MAX_FILE_SIZE = 1024 * 1024
    MAX_FILES_PER_PROJECT = 5000

    def __init__(self):
        self.indexes: Dict[str, FileIndex] = {}

    def detect_language(self, file_path: str) -> str:
        ext = Path(file_path).suffix.lower()
        for lang, exts in self.LANGUAGE_EXTENSIONS.items():
            if ext in exts:
                return lang
        return "unknown"

    def should_skip_file(self, file_path: str) -> bool:
        if os.path.getsize(file_path) > self.MAX_FILE_SIZE:
            return True
        
        for pattern in self.SKIP_FILE_PATTERNS:
            if re.match(pattern, os.path.basename(file_path), re.IGNORECASE):
                return True
        
        return False

    def should_skip_dir(self, dir_name: str) -> bool:
        return dir_name in self.SKIP_DIRS or dir_name.startswith(".")

    def extract_snippets_from_file(
        self, file_path: str, rel_path: str, language: str
    ) -> List[CodeSnippet]:
        snippets: List[CodeSnippet] = []
        
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except (IOError, OSError):
            return snippets

        lines = content.splitlines()
        last_modified = os.path.getmtime(file_path)

        file_snippet = CodeSnippet(
            file_path=file_path,
            rel_path=rel_path,
            content=content,
            language=language,
            line_start=1,
            line_end=len(lines),
            snippet_type="file",
            last_modified=last_modified,
        )
        snippets.append(file_snippet)

        function_snippets = self._extract_functions(content, file_path, rel_path, language, lines, last_modified)
        snippets.extend(function_snippets)

        class_snippets = self._extract_classes(content, file_path, rel_path, language, lines, last_modified)
        snippets.extend(class_snippets)

        return snippets

    def _extract_functions(
        self, content: str, file_path: str, rel_path: str, language: str,
        lines: List[str], last_modified: float
    ) -> List[CodeSnippet]:
        snippets: List[CodeSnippet] = []

        if language == "python":
            func_pattern = re.compile(r"^(\s*)def\s+([a-zA-Z_]\w*)\s*\(")
        elif language in ("javascript", "typescript"):
            func_pattern = re.compile(r"^\s*(?:(?:export\s+)?(?:async\s+)?function\s+|(?:const|let|var)\s+([a-zA-Z_]\w*)\s*=\s*(?:async\s+)?\(|(?:async\s+)?([a-zA-Z_]\w*)\s*:\s*(?:async\s+)?\()")
        elif language == "java":
            func_pattern = re.compile(r"^\s*(?:public|private|protected)?\s*(?:static\s+)?[a-zA-Z_][\w<>[\],\s]*\s+([a-zA-Z_]\w*)\s*\(")
        else:
            func_pattern = re.compile(r"^\s*(?:func|function|fn)\s+([a-zA-Z_]\w*)\s*\(")

        current_func = None
        base_indent = 0
        func_lines: List[str] = []

        for i, line in enumerate(lines, 1):
            match = func_pattern.match(line)
            
            if match and current_func is None:
                indent_match = re.match(r"^(\s*)", line)
                base_indent = len(indent_match.group(1)) if indent_match else 0
                current_func = match.group(2) or match.group(1) or "anonymous"
                func_start = i
                func_lines = [line]
            elif current_func is not None:
                line_indent_match = re.match(r"^(\s*)", line)
                line_indent = len(line_indent_match.group(1)) if line_indent_match else 0
                
                if line.strip() and line_indent <= base_indent and not re.match(r"^\s*[)}\]]", line):
                    snippet = CodeSnippet(
                        file_path=file_path,
                        rel_path=rel_path,
                        content="\n".join(func_lines),
                        language=language,
                        line_start=func_start,
                        line_end=i - 1,
                        snippet_type="function",
                        symbol_name=current_func,
                        last_modified=last_modified,
                    )
                    snippets.append(snippet)
                    current_func = None
                    
                    if func_pattern.match(line):
                        indent_match = re.match(r"^(\s*)", line)
                        base_indent = len(indent_match.group(1)) if indent_match else 0
                        current_func = match.group(2) or match.group(1) or "anonymous"
                        func_start = i
                        func_lines = [line]
                    else:
                        func_lines = []
                else:
                    func_lines.append(line)

        if current_func and func_lines:
            snippet = CodeSnippet(
                file_path=file_path,
                rel_path=rel_path,
                content="\n".join(func_lines),
                language=language,
                line_start=func_start,
                line_end=len(lines),
                snippet_type="function",
                symbol_name=current_func,
                last_modified=last_modified,
            )
            snippets.append(snippet)

        return snippets

    def _extract_classes(
        self, content: str, file_path: str, rel_path: str, language: str,
        lines: List[str], last_modified: float
    ) -> List[CodeSnippet]:
        snippets: List[CodeSnippet] = []

        if language == "python":
            class_pattern = re.compile(r"^(\s*)class\s+([a-zA-Z_]\w*)")
        elif language in ("javascript", "typescript"):
            class_pattern = re.compile(r"^\s*(?:export\s+)?class\s+([a-zA-Z_]\w*)")
        elif language == "java":
            class_pattern = re.compile(r"^\s*(?:public|private|protected)?\s*(?:abstract\s+)?(?:final\s+)?class\s+([a-zA-Z_]\w*)")
        else:
            return snippets

        current_class = None
        base_indent = 0
        class_lines: List[str] = []

        for i, line in enumerate(lines, 1):
            match = class_pattern.match(line)
            
            if match and current_class is None:
                indent_match = re.match(r"^(\s*)", line)
                base_indent = len(indent_match.group(1)) if indent_match else 0
                current_class = match.group(2) or match.group(1)
                class_start = i
                class_lines = [line]
            elif current_class is not None:
                line_indent_match = re.match(r"^(\s*)", line)
                line_indent = len(line_indent_match.group(1)) if line_indent_match else 0
                
                if line.strip() and line_indent <= base_indent and i > class_start:
                    snippet = CodeSnippet(
                        file_path=file_path,
                        rel_path=rel_path,
                        content="\n".join(class_lines),
                        language=language,
                        line_start=class_start,
                        line_end=i - 1,
                        snippet_type="class",
                        symbol_name=current_class,
                        last_modified=last_modified,
                    )
                    snippets.append(snippet)
                    current_class = None
                    class_lines = []
                else:
                    class_lines.append(line)

        if current_class and class_lines:
            snippet = CodeSnippet(
                file_path=file_path,
                rel_path=rel_path,
                content="\n".join(class_lines),
                language=language,
                line_start=class_start,
                line_end=len(lines),
                snippet_type="class",
                symbol_name=current_class,
                last_modified=last_modified,
            )
            snippets.append(snippet)

        return snippets

    def index_project(self, project_path: str, force_reindex: bool = False) -> FileIndex:
        project_path = os.path.abspath(project_path)
        
        if project_path in self.indexes and not force_reindex:
            return self.indexes[project_path]

        index = FileIndex(
            project_path=project_path,
            last_indexed=time.time(),
        )

        file_count = 0
        for root, dirs, files in os.walk(project_path):
            dirs[:] = [d for d in dirs if not self.should_skip_dir(d)]
            
            for filename in files:
                if file_count >= self.MAX_FILES_PER_PROJECT:
                    break
                
                file_path = os.path.join(root, filename)
                
                if self.should_skip_file(file_path):
                    continue
                
                language = self.detect_language(file_path)
                if language == "unknown":
                    continue
                
                rel_path = os.path.relpath(file_path, project_path)
                index.file_languages[rel_path] = language
                
                snippets = self.extract_snippets_from_file(file_path, rel_path, language)
                for snippet in snippets:
                    snippet_id = f"{rel_path}:{snippet.snippet_type}:{snippet.line_start}"
                    if snippet.symbol_name:
                        snippet_id += f":{snippet.symbol_name}"
                    index.snippets[snippet_id] = snippet
                
                file_count += 1

        index.file_count = file_count
        index.last_indexed = time.time()
        self.indexes[project_path] = index

        return index

    def get_index(self, project_path: str) -> Optional[FileIndex]:
        project_path = os.path.abspath(project_path)
        return self.indexes.get(project_path)

    def remove_index(self, project_path: str) -> bool:
        project_path = os.path.abspath(project_path)
        if project_path in self.indexes:
            del self.indexes[project_path]
            return True
        return False

    def list_indexed_projects(self) -> List[str]:
        return list(self.indexes.keys())
