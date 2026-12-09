"""Write data/raw/80000hours/meta.json from podcast.jsonl and articles.jsonl."""
import json, collections, datetime, os

from field_overview.data import need

need("data/raw/80000hours/podcast.jsonl", "data/raw/80000hours/articles.jsonl")

D = 'data/raw/80000hours/'
def load(n): return [json.loads(l) for l in open(D + n)]
p, a = load('podcast.jsonl'), load('articles.jsonl')
def rng(xs):
    d = sorted(x['date'] for x in xs if x.get('date')); return [d[0], d[-1]] if d else None
failed = json.load(open(D + 'failed_urls.json')) if os.path.exists(D + 'failed_urls.json') else []
meta = {
 'scraped_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'method': 'URLs from sitemap index https://80000hours.org/sitemap.xml (podcast, podcast_after_hours, problem_profile, career_profile, article, ai_career_guide_page, careerguidepage, skill_set sitemaps; plus post-sitemap entries whose slug matches AI keywords). One GET per page, 1.2 s delay, UA "field-overview-2026 research scraper", robots.txt respected (no disallowed paths touched). Transcript = paragraphs/headings under the "Transcript" h2 of each episode page (table of contents removed; speaker turns kept as "Name: ..."). Article text = headings/paragraphs/list items of <main> up to the newsletter/advice footer. Dates from JSON-LD datePublished (fallback sitemap lastmod).',
 'podcast': {'n': len(p), 'n_main_series': sum(1 for x in p if x.get('podcast_series') == 'main'),
             'n_after_hours': sum(1 for x in p if x.get('podcast_series') == 'after_hours'),
             'n_ai_related': sum(x['ai_related'] for x in p), 'n_empty_transcript': sum(1 for x in p if x['n_words'] < 200),
             'n_with_episode_number': sum(1 for x in p if x.get('episode_number')), 'n_with_guests': sum(1 for x in p if x['guests_or_authors']),
             'date_range': rng(p), 'total_words': sum(x['n_words'] for x in p)},
 'articles': {'n': len(a), 'n_ai_related': sum(x['ai_related'] for x in a), 'by_type': dict(collections.Counter(x['article_type'] for x in a)),
              'ai_related_by_type': dict(collections.Counter(x['article_type'] for x in a if x['ai_related'])),
              'n_short_text_lt200w': sum(1 for x in a if x['n_words'] < 200), 'date_range': rng(a), 'total_words': sum(x['n_words'] for x in a)},
 'failed_urls': failed,
 'notes': 'ai_related is a crude keyword check (title/description/slug/sections: AI, AGI, alignment, machine learning, artificial intelligence, LLM, OpenAI, Anthropic, DeepMind, ...); to be screened properly by the Jev classifier. guests_or_authors for podcasts is a heuristic parse of the episode title ("<Name> on ..."), empty for compilations/unparsed titles. Both podcast series (main + After Hours) are in podcast.jsonl, distinguished by podcast_series. Articles also carry article_type; blog posts included only if the slug looked AI-related (not an exhaustive blog crawl). Problem profile "risks from power-seeking AI" now lives at /problem-profiles/loss-of-control/ (renamed).',
}
json.dump(meta, open(D + 'meta.json', 'w'), indent=2)
print(json.dumps(meta, indent=1)[:2500])
