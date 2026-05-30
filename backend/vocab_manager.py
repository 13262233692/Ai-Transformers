import json
import os
from typing import Dict, List, Set, Optional


class VocabManager:
    DEFAULT_VOCAB = {
        "python": [
            "def", "class", "import", "from", "return", "if", "else", "elif", "for", "while",
            "try", "except", "finally", "with", "as", "lambda", "yield", "raise", "assert",
            "pass", "break", "continue", "in", "not", "and", "or", "is", "None", "True", "False",
            "print", "len", "range", "enumerate", "zip", "map", "filter", "sorted", "reversed",
            "list", "dict", "set", "tuple", "str", "int", "float", "bool", "type", "isinstance",
            "self", "super", "__init__", "__name__", "__main__", "async", "await"
        ],
        "javascript": [
            "function", "const", "let", "var", "return", "if", "else", "for", "while", "do",
            "switch", "case", "break", "continue", "try", "catch", "finally", "throw", "new",
            "this", "class", "extends", "super", "import", "export", "default", "from", "as",
            "async", "await", "yield", "typeof", "instanceof", "in", "of", "null", "undefined",
            "true", "false", "console", "log", "Array", "Object", "String", "Number", "Boolean",
            "Promise", "Map", "Set", "=>"
        ],
        "java": [
            "public", "private", "protected", "class", "interface", "extends", "implements",
            "return", "if", "else", "for", "while", "do", "switch", "case", "break", "continue",
            "try", "catch", "finally", "throw", "throws", "new", "this", "super", "import",
            "package", "static", "final", "void", "int", "String", "boolean", "double", "float",
            "long", "short", "byte", "char", "null", "true", "false", "System", "out", "println"
        ]
    }

    def __init__(self, vocab_file: str = "vocab.json"):
        self.vocab_file = vocab_file
        self.vocabularies: Dict[str, Set[str]] = {}
        self._load_vocab()

    def _load_vocab(self):
        if os.path.exists(self.vocab_file):
            with open(self.vocab_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.vocabularies = {k: set(v) for k, v in data.items()}
        else:
            self.vocabularies = {k: set(v) for k, v in self.DEFAULT_VOCAB.items()}
            self._save_vocab()

    def _save_vocab(self):
        data = {k: list(v) for k, v in self.vocabularies.items()}
        with open(self.vocab_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

    def get_vocab(self, language: str) -> List[str]:
        return list(self.vocabularies.get(language, set()))

    def add_keyword(self, language: str, keyword: str) -> bool:
        if language not in self.vocabularies:
            self.vocabularies[language] = set()
        if keyword in self.vocabularies[language]:
            return False
        self.vocabularies[language].add(keyword)
        self._save_vocab()
        return True

    def remove_keyword(self, language: str, keyword: str) -> bool:
        if language not in self.vocabularies:
            return False
        if keyword not in self.vocabularies[language]:
            return False
        self.vocabularies[language].remove(keyword)
        self._save_vocab()
        return True

    def list_languages(self) -> List[str]:
        return list(self.vocabularies.keys())

    def create_language(self, language: str, keywords: Optional[List[str]] = None) -> bool:
        if language in self.vocabularies:
            return False
        self.vocabularies[language] = set(keywords or [])
        self._save_vocab()
        return True

    def delete_language(self, language: str) -> bool:
        if language not in self.vocabularies:
            return False
        del self.vocabularies[language]
        self._save_vocab()
        return True
