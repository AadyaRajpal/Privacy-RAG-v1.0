from pathlib import Path

p = Path("back/app/database/repository.py")
text = p.read_text(encoding="utf-8")

# Extract the two class-level SQL blocks.
start = text.index("    _VECTOR_SEARCH_SQL = text(")
end = text.index("    _HYBRID_SEARCH_SQL =", start)

blocks = text[start:end]

# Remove them from inside the class.
text = text[:start] + text[end:]

# Convert class indentation to module-level indentation.
blocks = "\n".join(
    line[4:] if line.startswith("    ") else line
    for line in blocks.splitlines()
).strip() + "\n\n"

# Insert before the existing module-level hybrid SQL.
marker = "_HYBRID_SEARCH_SQL = text("
idx = text.index(marker)

text = text[:idx] + blocks + text[idx:]

p.write_text(text, encoding="utf-8")
print("Moved vector/keyword SQL constants to module level.")
