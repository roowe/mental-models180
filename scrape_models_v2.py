#!/usr/bin/env python3
"""Structured scraper for Analogy mental model pages."""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

BASE_URL = "https://analogypkm.com/experience/mental-models/"
DEFAULT_OUTPUT_DIR = "mental_models"
DEFAULT_DELAY = 1.0
TIMEOUT_SECONDS = 30
STALE_OUTPUT_MARKERS = (
    "让知识主动找到你",
    "Chrome 扩展",
    "AI-Driven Knowledge Management",
    "Smart Copilot for Notion PKM",
)


@dataclass(slots=True)
class ModelCard:
    link: str
    number: str
    title: str
    title_en: str
    description: str


@dataclass(slots=True)
class ModelDetail:
    number: str
    title: str
    title_en: str
    description: str
    source_url: str
    sections: list[tuple[str, str]]


def normalize_url(url: str) -> str:
    parts = urlsplit(url)
    path = quote(parts.path, safe="/%")
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/145.0.0.0 Safari/537.36"
            ),
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,"
                "image/avif,image/webp,image/apng,*/*;q=0.8"
            ),
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
            "Upgrade-Insecure-Requests": "1",
        }
    )
    return session


def fetch_soup(session: requests.Session, url: str) -> tuple[BeautifulSoup, str]:
    normalized_url = normalize_url(url)
    response = session.get(normalized_url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    response.encoding = "utf-8"
    return BeautifulSoup(response.text, "html.parser"), response.url


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def node_text(node: Tag | None) -> str:
    if node is None:
        return ""
    return clean_text(node.get_text(" ", strip=True))


def parse_model_cards(soup: BeautifulSoup) -> list[ModelCard]:
    cards: list[ModelCard] = []
    for card in soup.select("a.model-card"):
        link = card.get("href", "").strip()
        if not link:
            continue
        cards.append(
            ModelCard(
                link=link,
                number=node_text(card.select_one(".model-card-number")).replace("#", ""),
                title=node_text(card.select_one(".model-card-title")),
                title_en=node_text(card.select_one(".model-card-title-en")),
                description=node_text(card.select_one(".model-card-desc")),
            )
        )
    return cards


def is_detail_page(soup: BeautifulSoup) -> bool:
    return bool(
        soup.select_one(".hero-section .hero-title")
        and soup.select_one(".detail-card")
        and soup.select(".detail-card .detail-section")
    )


def render_inline(node: Tag | NavigableString, base_url: str) -> str:
    if isinstance(node, Comment):
        return ""

    if isinstance(node, NavigableString):
        return clean_text(str(node))

    if not isinstance(node, Tag):
        return ""

    children = "".join(render_inline(child, base_url) for child in node.children)
    text = clean_text(children)

    if node.name == "a":
        href = node.get("href", "").strip()
        if href and text:
            return f"[{text}]({urljoin(base_url, href)})"
        return text

    if node.name in {"strong", "b"}:
        return f"**{text}**" if text else ""

    if node.name in {"em", "i"}:
        return f"*{text}*" if text else ""

    if node.name == "code":
        return f"`{text}`" if text else ""

    if node.name == "br":
        return "\n"

    return text


def render_list(items: Iterable[Tag], ordered: bool, base_url: str) -> list[str]:
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        text = render_inline(item, base_url)
        if not text:
            continue
        prefix = f"{index}. " if ordered else "- "
        lines.append(f"{prefix}{text}")
    return lines


def render_blocks(container: Tag, base_url: str) -> str:
    lines: list[str] = []

    for child in container.children:
        if isinstance(child, Comment):
            continue

        if isinstance(child, NavigableString):
            text = clean_text(str(child))
            if text:
                lines.append(text)
                lines.append("")
            continue

        if not isinstance(child, Tag):
            continue

        if child.name == "p":
            text = render_inline(child, base_url)
            if text:
                lines.append(text)
                lines.append("")
            continue

        if child.name == "ol":
            lines.extend(render_list(child.find_all("li", recursive=False), True, base_url))
            lines.append("")
            continue

        if child.name == "ul":
            lines.extend(render_list(child.find_all("li", recursive=False), False, base_url))
            lines.append("")
            continue

        if child.name == "blockquote":
            text = render_inline(child, base_url)
            if text:
                lines.append(f"> {text}")
                lines.append("")
            continue

        text = render_inline(child, base_url)
        if text:
            lines.append(text)
            lines.append("")

    while lines and not lines[-1]:
        lines.pop()

    return "\n".join(lines)


def infer_description(sections: list[tuple[str, str]]) -> str:
    if not sections:
        return ""

    first_section_body = sections[0][1]
    for line in first_section_body.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith(("## ", "1. ", "- ", "> ")):
            return stripped
    return ""


def parse_detail_page(
    soup: BeautifulSoup,
    source_url: str,
    fallback: ModelCard | None = None,
) -> ModelDetail:
    if not is_detail_page(soup):
        raise ValueError("page does not match the expected mental model detail structure")

    hero_number = node_text(soup.select_one(".hero-section .model-number"))
    number_match = re.search(r"#\s*(\d+)", hero_number)
    number = number_match.group(1) if number_match else (fallback.number if fallback else "")

    title = node_text(soup.select_one(".hero-section .hero-title")) or (fallback.title if fallback else "")
    title_en = node_text(soup.select_one(".hero-section .hero-title-en")) or (
        fallback.title_en if fallback else ""
    )

    sections: list[tuple[str, str]] = []
    for section in soup.select(".detail-card .detail-section"):
        heading = node_text(section.select_one(".section-title"))
        content = section.select_one(".section-content")
        body = render_blocks(content, source_url) if content else ""
        if heading and body:
            sections.append((heading, body))

    description = fallback.description if fallback else ""
    if not description:
        description = infer_description(sections)

    return ModelDetail(
        number=number,
        title=title,
        title_en=title_en,
        description=description,
        source_url=source_url,
        sections=sections,
    )


def clean_filename(value: str) -> str:
    value = value.replace(" ", "_")
    value = re.sub(r"[<>:\"/\\\\|?*]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._")
    return value[:120]


def build_output_filename(detail: ModelDetail) -> str:
    stem = detail.title_en or detail.title
    if not stem:
        stem = f"model_{detail.number or 'unknown'}"
    return clean_filename(f"{detail.number.zfill(3)}_{stem}.md")


def render_markdown(detail: ModelDetail) -> str:
    lines = [f"# {detail.title}", ""]

    if detail.title_en:
        lines.append(f"**English**: {detail.title_en}")
        lines.append("")

    if detail.number:
        lines.append(f"**编号**: #{detail.number}")
        lines.append("")

    lines.append(f"**来源**: [{detail.source_url}]({detail.source_url})")
    lines.append("")

    if detail.description:
        lines.append(f"> {detail.description}")
        lines.append("")

    lines.append("---")
    lines.append("")

    for heading, body in detail.sections:
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(body)
        lines.append("")

    while lines and not lines[-1]:
        lines.pop()

    return "\n".join(lines) + "\n"


def output_is_clean(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 300:
        return False

    content = path.read_text(encoding="utf-8")
    if any(marker in content for marker in STALE_OUTPUT_MARKERS):
        return False

    required_headings = ("## 核心概念", "## 应用案例", "## 关键要点")
    return all(heading in content for heading in required_headings)


def write_detail(detail: ModelDetail, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / build_output_filename(detail)
    output_path.write_text(render_markdown(detail), encoding="utf-8")
    return output_path


def process_single_url(
    session: requests.Session,
    url: str,
    output_dir: Path,
    force: bool,
) -> Path:
    soup, final_url = fetch_soup(session, url)
    detail = parse_detail_page(soup, final_url)
    output_path = output_dir / build_output_filename(detail)

    if not force and output_is_clean(output_path):
        return output_path

    return write_detail(detail, output_dir)


def crawl_all(
    session: requests.Session,
    output_dir: Path,
    force: bool,
    limit: int | None,
    delay: float,
) -> tuple[int, int]:
    listing_soup, _ = fetch_soup(session, BASE_URL)
    cards = parse_model_cards(listing_soup)
    if limit is not None:
        cards = cards[:limit]

    written = 0
    skipped = 0

    for index, card in enumerate(cards, start=1):
        url = urljoin(BASE_URL, card.link)
        soup, final_url = fetch_soup(session, url)
        detail = parse_detail_page(soup, final_url, fallback=card)
        output_path = output_dir / build_output_filename(detail)

        if not force and output_is_clean(output_path):
            skipped += 1
            print(f"[{index}/{len(cards)}] skip {output_path.name}")
            continue

        write_detail(detail, output_dir)
        written += 1
        print(f"[{index}/{len(cards)}] saved {output_path.name}")

        if delay > 0 and index != len(cards):
            time.sleep(delay)

    return written, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape Analogy mental model pages.")
    parser.add_argument("--url", help="Fetch one detail page directly.")
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for markdown output. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument("--limit", type=int, help="Only crawl the first N listing cards.")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="Delay between requests.")
    parser.add_argument("--force", action="store_true", help="Rewrite output even if it looks clean.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    with build_session() as session:
        if args.url:
            output_path = process_single_url(session, args.url, output_dir, args.force)
            print(f"saved {output_path}")
            return

        written, skipped = crawl_all(session, output_dir, args.force, args.limit, args.delay)
        print(f"written={written} skipped={skipped}")


if __name__ == "__main__":
    main()
