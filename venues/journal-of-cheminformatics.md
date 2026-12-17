# Venue: Journal of Cheminformatics

<!-- What this venue asks for, looked up once and read from here afterwards. It holds facts about the venue only, so
     the file can be copied to another paper; how this paper fits it goes in paper_idea.md.
     Source: the venue's own page, or "secondary: <URL>" for a mirror, an index or a third party.
     Checked: YYYY-MM-DD, the day that row was read. Looked for without success: write "not found" and the date.

     WARNING, 2026-12-17: the journal's own pages could not be read. Every
     jcheminf.biomedcentral.com URL now redirects to link.springer.com/journal/13321/..., which answers
     an automated request with a 303 to an idp.springer.com sign-in page. The rows below come from DOAJ and
     from the full text of 14 articles the journal has just published. "Observed in N of M" says what was
     accepted, NOT what the instructions require. Rows marked "not found" must be read by a human with a
     browser before the manuscript is submitted. Do not fill them from memory. -->

| Fact | Value | Source | Checked |
|---|---|---|---|
| Publisher, ISSN, home page | BMC (Springer Nature); eISSN 1758-2946, no print ISSN; https://jcheminf.biomedcentral.com/ | secondary: https://doaj.org/api/search/journals/issn%3A1758-2946 | 2026-12-17 |
| Scope (short quote) | not found — page is behind the sign-in wall; read https://link.springer.com/journal/13321/aims-and-scope by hand | — | 2026-12-17 |
| Article types | Observed labels: Research and Database. Database papers replace Methods/Results with "Construction and content" and "Utility and discussion" (2 of 14). The full list of types is not found | secondary: Europe PMC full text, sample below | 2026-12-17 |
| Length limits | Not found. Observed: no sign of a tight cap, roughly 6,700 to 14,500 words of text with headings and captions, 2 to 11 figures (one article has 46) and 1 to 10 tables, in the 13 complete articles | secondary: Europe PMC full text, sample below | 2026-12-17 |
| Abstract format and limit | **"Scientific contribution" heading: observed in 14 of 14**, always those words, as the closing block, 30 to 116 words (13 measured). The rest is one unstructured paragraph in 13 of 14 (one uses Background/Methods/Results/Conclusion). Whole abstract with that block: 163 to 367 words, 2 of 14 over 350. The limit itself is **not found** | secondary: Europe PMC full text, sample below | 2026-12-17 |
| File formats (Word, LaTeX class) | not found. This project uses Springer's class via `paper_springer.tex` | project record (`CHANGELOG.md`), not the journal | 2026-12-17 |
| Reference style | Numbered, per the project's own record; the style file is not verified against the instructions | project record (`CHANGELOG.md`), not the journal | 2026-12-17 |
| Figures | not found — read by hand | — | 2026-12-17 |
| Required declarations and checklists | What is mandatory is not found. Observed at the end, in this order: Supplementary Information, Acknowledgements, (Abbreviations), **Author contributions, Funding, Data availability, Declarations > Competing interests**. Data availability and Competing interests in 13 of 13, Ethics approval in 2 of 13. Titles are "Data availability" and "Author contributions", not the older BMC "Availability of data and materials" and "Authors' contributions" | secondary: Europe PMC full text, sample below (13 articles: the XML of the Database one stops after the Introduction) | 2026-12-17 |
| Data and code policy | Whether deposition with a DOI is mandatory is **not found**. Observed: 13 of 13 have the statement; 12 of 13 link a GitHub repository; only 3 of 13 add an archive DOI (Zenodo or figshare); 2 of 13 have a separate "Code availability". So articles without an archive DOI are being published, which does not show that the rule allows it | secondary: Europe PMC full text, sample below | 2026-12-17 |
| Policy on AI use | Not found. Observed: 2 of 14 disclose AI help with the language, one in the Acknowledgements and one under "AI use disclosure"; both name the tool | secondary: Europe PMC full text, sample below | 2026-12-17 |
| Open access and cost (APC) | Full open access. APC EUR 1990 / USD 2390 / GBP 1690. Licence CC BY 4.0 (CC BY-NC-ND 4.0 also offered). Waivers for certain countries | secondary: DOAJ API; waiver list https://www.springernature.com/gp/open-research/policies/journal-policies/apc-waiver-countries | 2026-12-17 |
| Quartile (index, category, year) | not checked on purpose. Look the eISSN 1758-2946 up in JCR or Web of Science; do not take a quartile from this file or from a third-party site | — | 2026-12-17 |
| Review times in days (first decision, after review, acceptance, online) | The journal's own figures are not found. DOAJ: 14 weeks on average from submission to publication. Observed in the 6 articles with dates: received to accepted 59, 84, 108, 157, 167 and 201 days (median 132); accepted to online 11 to 63 (median 17). Accepted papers only, so it says nothing about rejections | secondary: DOAJ API (`publication_time_weeks`) and Europe PMC full text, sample below | 2026-12-17 |

## Other requirements

- **Peer review model**: single anonymous peer review. Source: secondary, DOAJ API, which cites
  https://jcheminf.biomedcentral.com/about. Checked 2026-12-17. The authors are not anonymised, so the
  manuscript does not need blinding.
- **Plagiarism screening** is run on submissions, and the journal is preserved in CLOCKSS, LOCKSS, PMC and
  Portico. Source: secondary, DOAJ API. Checked 2026-12-17.
- **Volume and DOI pattern**: 2026 is volume 18; DOIs take the form `10.1186/s13321-026-NNNNN-N`. Useful for
  checking that a citation to a 2026 article in this journal is well formed. Source: secondary, Europe PMC
  REST search. Checked 2026-12-17.
- **The Scientific contribution statement** closes the abstract under exactly that heading in the 14 articles read, and says
  what the work adds to the field. An earlier version of this file said 3 of 5: the Europe PMC *search* drops the block in
  half of the articles, and only the full text shows it. Its word limit is not found.
- **Section order**: Methods come second, before Results, in 10 of the 11 research articles; one puts them last.
- **Keywords**: 5 to 7 in the 6 articles that expose them.

## Sample

The 14 most recent open articles on 2026-12-17, published online 2026-11-24 to 2026-12-14, read through
`https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML`: PMC13813695, PMC13815961, PMC13816001, PMC13825504,
PMC13835893, PMC13836018, PMC13836065, PMC13836106, PMC13836121, PMC13843010, PMC13843148, PMC13846467, PMC13866401,
PMC13871502.

## To read by hand before submitting

https://jcheminf.biomedcentral.com/submission-guidelines (link given by DOAJ), in this order: the data and code policy, the
abstract limit and that of the Scientific contribution, the policy on AI use, the aims and scope.
