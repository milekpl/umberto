"""Comprehensive fix: remove dead code injected into IndexConfig and restore get_indexed_files_count."""
from pathlib import Path

path = Path(r'd:\git\umberto\src\services\index_service.py')
content = path.read_text(encoding='utf-8')

# ── 1. Replace broken _load_metadata (the whole body up to the next def) ──

OLD_LOAD = (
    '    def _load_metadata(self) -> Optional[Dict]:\n'
    '        """Load index metadata from sidecar JSON file."""\n'
    '        try:\n'
    '            metadata_path = self._get_metadata_path()\n'
    '            if metadata_path.exists():\n'
    '                with open(metadata_path, \'r\', encoding=\'utf-8\') as f:\n'
    '                    return json.load(f)\n'
    '            return None\n'
    '        except Exception as e:\n'
    '            logger.error(f"Failed to load metadata: {e}")\n'
    '            return None\n'
    '            """Load index metadata from sidecar JSON file.\n'
    '        \n'
    '            Tries new collection-specific location first, falls back to old shared location\n'
    '            for backward compatibility with existing data.\n'
    '            """\n'
    '            try:\n'
    '                metadata_path = self._get_metadata_path()\n'
    '            \n'
    '                # Try new collection-specific location\n'
    '                if metadata_path.exists():\n'
    '                    with open(metadata_path, \'r\', encoding=\'utf-8\') as f:\n'
    '                        return json.load(f)\n'
    '            \n'
    '                # Fallback to old shared location for backward compatibility\n'
    '                old_metadata_path = Path(self.config.qdrant_path) / INDEX_METADATA_FILE\n'
    '                if old_metadata_path.exists():\n'
    '                    logger.debug(f"Migrating metadata from old location: {old_metadata_path}")\n'
    '                    with open(old_metadata_path, \'r\', encoding=\'utf-8\') as f:\n'
    '                        metadata = json.load(f)\n'
    '                \n'
    '                    # Auto-migrate to new location\n'
    '                    try:\n'
    '                        metadata_path.parent.mkdir(parents=True, exist_ok=True)\n'
    '                        with open(metadata_path, \'w\', encoding=\'utf-8\') as f:\n'
    '                            json.dump(metadata, f, indent=2, ensure_ascii=False)\n'
    '                        logger.debug(f"Migrated metadata to new location: {metadata_path}")\n'
    '                    except Exception as migrate_e:\n'
    '                        logger.warning(f"Could not migrate metadata to new location: {migrate_e}")\n'
    '                \n'
    '                    return metadata\n'
    '            \n'
    '                return None\n'
    '            except Exception as e:\n'
    '                logger.error(f"Failed to load metadata: {e}")\n'
    '                return None\n'
)

NEW_LOAD = (
    '    def _load_metadata(self) -> Optional[Dict]:\n'
    '        """Load index metadata. Tries collection-specific path first,\n'
    '        then falls back to the old shared path for backward compatibility.\n'
    '        """\n'
    '        try:\n'
    '            metadata_path = self._get_metadata_path()\n'
    '            if metadata_path.exists():\n'
    '                with open(metadata_path, \'r\', encoding=\'utf-8\') as f:\n'
    '                    return json.load(f)\n'
    '            # Fallback: old shared location written before per-collection isolation\n'
    '            old_metadata_path = Path(self.config.qdrant_path) / INDEX_METADATA_FILE\n'
    '            if old_metadata_path.exists():\n'
    '                with open(old_metadata_path, \'r\', encoding=\'utf-8\') as f:\n'
    '                    return json.load(f)\n'
    '            return None\n'
    '        except Exception as e:\n'
    '            logger.error(f"Failed to load metadata: {e}")\n'
    '            return None\n'
)

assert OLD_LOAD in content, 'OLD_LOAD block not found – check indentation/whitespace'
content = content.replace(OLD_LOAD, NEW_LOAD, 1)
print('_load_metadata replaced OK')

# ── 2. Replace broken get_indexed_files_count ──

OLD_COUNT = (
    '    def get_indexed_files_count(self) -> int:\n'
    '        """Get count of indexed files without loading the full list. Fast and memory-efficient."""\n'
    '        metadata = self._load_metadata()\n'
    '        if metadata and "indexed_files" in metadata:\n'
    '            return len(metadata["indexed_files"])\n'
    '        return 0\n'
    '            """Get count of indexed files without loading the full list. \n'
    '        \n'
    '            Falls back to querying Qdrant directly if metadata is not available.\n'
    '            Fast and memory-efficient.\n'
    '            """\n'
    '            # Try metadata first (fastest)\n'
    '            metadata = self._load_metadata()\n'
    '            if metadata and "indexed_files" in metadata:\n'
    '                return len(metadata["indexed_files"])\n'
    '        \n'
    '            # Fallback to querying Qdrant directly for unique file count\n'
    '            if self.qdrant:\n'
    '                try:\n'
    '                    from qdrant_client.models import Filter\n'
    '                \n'
    '                    unique_files = set()\n'
    '                    scroll_offset = None\n'
    '                    limit = 100\n'
    '                \n'
    '                    while True:\n'
    '                        try:\n'
    '                            scroll_result = self.qdrant.client.scroll(\n'
    '                                collection_name=self.config.collection_name,\n'
    '                                limit=limit,\n'
    '                                offset=scroll_offset,\n'
    '                                with_payload=True,\n'
    '                                with_vectors=False,\n'
    '                            )\n'
    '                        \n'
    '                            points = scroll_result[0]\n'
    '                            scroll_offset = scroll_result[1]\n'
    '                        \n'
    '                            # Extract unique file paths from payloads\n'
    '                            for point in points:\n'
    '                                if point.payload and "file_path" in point.payload:\n'
    '                                    unique_files.add(point.payload["file_path"])\n'
    '                        \n'
    '                            if scroll_offset is None:\n'
    '                                break\n'
    '                        except Exception as e:\n'
    '                            logger.debug(f"Error scrolling Qdrant: {e}")\n'
    '                            break\n'
    '                \n'
    '                    return len(unique_files)\n'
    '                except Exception as e:\n'
    '                    logger.warning(f"Could not query Qdrant for file count: {e}")\n'
    '        \n'
    '            return 0\n'
)

NEW_COUNT = (
    '    def get_indexed_files_count(self) -> int:\n'
    '        """Get count of unique indexed files without loading the full list."""\n'
    '        metadata = self._load_metadata()\n'
    '        if metadata and "indexed_files" in metadata:\n'
    '            return len(metadata["indexed_files"])\n'
    '        return 0\n'
)

assert OLD_COUNT in content, 'OLD_COUNT block not found – check indentation/whitespace'
content = content.replace(OLD_COUNT, NEW_COUNT, 1)
print('get_indexed_files_count replaced OK')

path.write_text(content, encoding='utf-8')
print('File written. Verifying syntax...')

import py_compile, sys
try:
    py_compile.compile(str(path), doraise=True)
    print('Syntax OK')
except py_compile.PyCompileError as e:
    print(f'SYNTAX ERROR: {e}')
    sys.exit(1)
