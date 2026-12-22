"""Check links, heading anchors and repository paths in maintained Markdown.

Like the layout checks, every function yields messages and changes nothing.
"""

from collections import Counter
from functools import cache
import posixpath
import re
from urllib.parse import unquote

from repository import ROOT_DIRECTORIES, alternatives, directories


# Imported references and dated reports keep their own links.
REFERENCE_DOCUMENTS = re.compile(
    r"^(?:vendor/|docs/(?:specifications|research|hardware)/)"
    r"|-\d{4}-\d{2}(?:-\d{2})?[^/]*\.md$|/audit-\d{4}"
)
# Pages beside the guides whose paths belong to another source tree, with the reason.
REFERENCE_PAGES = {
    "docs/architecture/arm/FEX/FEX-Testing-Infrastructure.md":
        "Names FEX sources.",
    "docs/development/capi-releases/references/github-workflow-syntax.md":
        "Copy of the GitHub manual.",
    "docs/development/emulation/qemu-x86-emulation-reference.md":
        "Names QEMU sources.",
    "docs/development/kvm-native-private-state/fixed-bank-wire/README.md":
        "Names a source of the older revision whose digest it records.",
    "docs/development/kvm-public-state/counterexamples/README.md":
        "Names a directory of the older revision that it rebuilds.",
    "docs/development/licensing/cargo-package-list.md":
        "Names Cargo sources.",
    "docs/development/macos-capi-linkedit/cargo-profiles.md":
        "Copy of the Cargo manual.",
}
# Lists former paths beside their replacements.
MIGRATION_RECORD = "docs/development/repository-migration.md"
# Validation records tied to a commit describe the root paths of that revision.
DATED_RECORDS = re.compile(r"^docs/architecture/user-mode/windows-crt-")
# Entries that left the repository root. A match starts at the root, so
# `guests/initrd/initrd.cpio.gz` and other current locations do not match.
FORMER_ROOT_PATH = re.compile(
    r"(?<![\w./-])(?:\.{1,2}/)*("
    r"(?:initrd_root|linux-(?:aarch64|armv6|x86_64)|microkernel)/[\w./-]*"
    r"|(?:assets/ida\.png|initrd\.cpio\.gz|rax\.entitlements|scripts/pgo-build\.sh)(?![\w-]))"
)

# A fenced block, which may open a quotation or list item.
FENCE = re.compile(
    r"^(?:[ \t>]|[-*+][ \t]|\d+[.)][ \t])*(?P<fence>`{3,}(?=[^`\n]*$)|~{3,})"
    r".*?(?:^[ \t>]*(?P=fence)[`~]*[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
# Text between equally long runs of backticks, within one paragraph. A blank
# line, list item, table row or heading ends the paragraph.
CODE_SPAN = re.compile(
    r"(?<!`)(?P<ticks>`+)(?!`)"
    r"(?P<code>(?:[^\n]|\n(?![ \t]*(?:\n|[-*+][ \t]|\d+[.)][ \t]|\||#{1,6}[ \t])))+?)"
    r"(?<!`)(?P=ticks)(?!`)"
)
# A path from the repository root, which may list alternatives as `{a,b}`. The
# lookbehind skips URLs, revisions such as `HEAD:src/` and longer paths.
ROOT_PATH = re.compile(
    r"(?<![\w./:$*<>{}-])(?:\./)?"
    rf"((?:{'|'.join(map(re.escape, sorted(ROOT_DIRECTORIES)))})/"
    r"(?:[\w./-]|\{(?:[^{}`]|\{[^{}`]*\})*\})*)"
    r"([*?<$\[]?)"
)

# `](target)`, `](<target>)` or `](target "title")`
LINK = re.compile(
    r"\]\(\s*(?:<([^<>\n]*)>|([^\s<>()]+(?:\([^\s()]*\)[^\s()]*)*))"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*\)"
)
# `[label]: target`, but not the footnote `[^1]: text`
DEFINITION = re.compile(r"^ {0,3}\[([^\]\n^][^\]\n]*)\]:\s*(\S+)", re.MULTILINE)
# `[text][label]`, or `[label][]`
REFERENCE = re.compile(r"(?<!\w)\[([^\[\]]*)\]\[([^\[\]]*)\]")
TAG = re.compile(r"<[a-zA-Z][^<>]*>")
TAG_TARGET = re.compile(r"\s(?:src|href)\s*=\s*[\"']([^\"']*)[\"']")
TAG_ANCHOR = re.compile(r"\s(?:id|name)\s*=\s*[\"']([^\"']*)[\"']")
# A URL. Its scheme has no dot here, so `page.md:10` counts as a local path.
EXTERNAL = re.compile(r"[a-zA-Z][\w+-]*:|//")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)


def named_paths(document, prose):
    """List the repository paths in the code spans and fenced blocks of a page.

    A wildcard or a placeholder such as `{name}` leaves only the directory
    above it to check.
    """
    quoted = [match[0] for match in FENCE.finditer(document)]
    quoted += [match["code"] for match in CODE_SPAN.finditer(prose)]
    for text in quoted:
        for path, wildcard in ROOT_PATH.findall(text):
            for named in alternatives(path):
                complete, placeholder, _ = named.partition("{")
                if wildcard or placeholder:
                    complete = complete.rpartition("/")[0]
                yield complete


def path_errors(path, document, prose, known):
    """Report former and missing paths. Some pages name those of their directory."""
    parents = ["", *directories([path])]
    dated = DATED_RECORDS.search(path)
    paths = {
        named
        for named in named_paths(document, prose)
        if not dated or named.partition("/")[0] not in {"src", "tests"}
    }
    if not dated:
        paths.update(FORMER_ROOT_PATH.findall(document))

    for named in sorted(paths):
        plain = named.rstrip("./")
        if not any(posixpath.join(parent, plain) in known for parent in parents):
            yield f"{path}: obsolete path {named}"


def label(text):
    """Compare the labels of reference links without case and line breaks."""
    return " ".join(text.split()).casefold()


def link_targets(prose):
    """List the targets of inline links, link definitions and HTML attributes."""
    for match in LINK.finditer(prose):
        yield match[1] or match[2] or ""
    for _, target in DEFINITION.findall(prose):
        yield target.strip("<>")
    for tag in TAG.findall(prose):
        yield from TAG_TARGET.findall(tag)


def anchors(document):
    """List the anchors of a page: its `#` headings as GitHub names them, and HTML ids."""
    prose = FENCE.sub("", document)
    found = {name for tag in TAG.findall(prose) for name in TAG_ANCHOR.findall(tag)}
    repeated = Counter()
    for heading in HEADING.findall(prose):
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        text = re.sub(r"</?a\b[^>]*>", "", text).strip().lower()
        name = re.sub(r"[^\w -]", "", text).replace(" ", "-")
        found.add(f"{name}-{repeated[name]}" if repeated[name] else name)
        repeated[name] += 1
    return found


def document_errors(path, document, known, anchors_of):
    """Check one page. `anchors_of` lists the anchors of another one."""
    prose = FENCE.sub("", document)
    if path != MIGRATION_RECORD:
        yield from path_errors(path, document, prose, known)

    # Brackets inside code are no links.
    prose = CODE_SPAN.sub("", prose)
    for link in link_targets(prose):
        if EXTERNAL.match(link):
            continue
        target, _, anchor = unquote(link).partition("#")
        resolved = path
        if target:
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        if resolved not in known and resolved != ".":
            yield f"{path}: broken link to {link}"
        elif anchor and resolved.endswith(".md") and anchor not in anchors_of(resolved):
            yield f"{path}: no heading for the link to {link}"

    defined = {label(name) for name, _ in DEFINITION.findall(prose)}
    for text, name in REFERENCE.findall(prose):
        if label(name or text) not in defined:
            yield f"{path}: no definition for the link [{name or text}]"


def link_errors(read, files, pages=()):
    """Resolve local links and named paths in maintained Markdown.

    `pages` lists single documents that name another source tree. Each of them
    has to need its exemption.
    """
    known = set(files) | directories(files)

    @cache
    def anchors_of(path):
        return anchors(read(path))

    for path in sorted(files):
        if path.endswith(".md") and path not in pages and not REFERENCE_DOCUMENTS.search(path):
            yield from document_errors(path, read(path), known, anchors_of)

    for path in sorted(pages):
        if path not in known or not any(document_errors(path, read(path), known, anchors_of)):
            yield f"{path}: remove the stale REFERENCE_PAGES entry"
