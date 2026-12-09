import json, urllib.request, time, sys

from field_overview.data import need

need()

def gql(q):
    req = urllib.request.Request("https://www.lesswrong.com/graphql", data=json.dumps({"query": q}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "field-overview-2026 research scraper"})
    with urllib.request.urlopen(req, timeout=120) as r: return json.load(r)
if __name__ == "__main__":
    for term in sys.argv[1:]:
        q = '{posts(input:{terms:{view:"new",query:%s,limit:15}}){results{_id title postedAt htmlUrl:pageUrl}}}' % json.dumps(term)
        d = gql(q)
        print(json.dumps(d)[:1500]); time.sleep(1.2)
