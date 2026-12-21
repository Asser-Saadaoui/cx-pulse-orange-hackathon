# Using CX Pulse

This guide is for the people who use the dashboard, not for the people who run it. To install and start it, see the [README](../README.md#run-it).

CX Pulse answers four questions about Orange Tunisie customers: **who** is about to leave, **why** they will call, **where** the network is hurting them, and **what to do first**. Every number comes from the team's three models: October churn risk (T1), the likely reason for the next contact (T2) and the QoE score (T3).

> [!IMPORTANT]
> - Customers appear only as tokens (`MSI_…`), sites as codes (`Zxx_####`) and points of sale as `PDV_…`. Never try to find out who is behind a token.
> - The **Données simulées** badge means the figures are random test data, not real results.
> - The app shows associations, not causes. A prediction is a probability, not a certainty.

## Who uses it, and for what

| Role | Their question | Where to start |
|---|---|---|
| **Sales adviser** (boutique, franchise, field) | Who do I call today, why will they call me, and what can I offer, or not offer? | Agent: "Qui appeler en premier pour PDV_… par valeur ?", then the customer view |
| **Customer care / CX manager** | Which customers are at risk, and which contact reasons are coming? | **Actions** → *Qui appeler en premier*, then the **Client** page |
| **Network team** | Which sites hurt the most customers, and why? | **Carte** with the *Dégradation radio* or *Incidents* layer, then **Actions** → *Quels sites réparer* |
| **Marketing** | Which segment should we target, with what message? | **Actions** → *Quel segment cibler*, then ask the agent why that segment |
| **Jury / manager** | Can I trust these numbers? | **Méthode & modèles** |

## The screen
- **Left sidebar:** the pages (Carte, Client, Actions, Réseau, Suivi client, Comparer, Méthode & modèles) and **Agent CX**. The button at the top left folds it away.
- **Search** (top, or **Ctrl K**): type at least 2 characters of a gouvernorat, a délégation, a site code or an `MSI_` token, then press Enter.
- **Filters** (top right):
  - *Tous produits / Mobile / Maxbox* picks the product line, and the segment menu keeps one segment.
  - **Filtres** also holds the **offer** and the **usage** (voix, navigation, vidéo). The usage changes which QoE the map and the figures use.
  - The filters apply to every page and stay when you click a link.
  - **Période** (Jour, Semaine, Mois) changes the network figures: degraded sites and degraded busy hours over the last day, week or month. Churn, QoE and contacts are monthly scores and stay the same.
  - **Vue initiale** (top right of the map) goes back to the flat map of the whole country.
  - **Agent CX** (round button, bottom right): suggested questions follow the page you are on. Conversations are kept in this browser; the clock icon lists them. If the agent cannot answer, it says so in plain words and what to do next. The answer appears as it is written, with a line of what the agent is checking; once done, "Vérifié dans les données" lists those checks.
  - **Site panel:** a chart of the site's degraded busy hours over the last 12 weeks against the 30 % line, with one sentence: new problem or chronic.
- **Agent CX** (header button or sidebar): opens the assistant in a panel on the right of the page, like a chat side panel. It stays open while you move between pages.
- **Données simulées:** shown while the app runs on test data. It disappears when the real results are loaded.
- **Everything is in the address bar.** The back button goes up one level, and a copied link reopens exactly the same view.

## Carte (map)
1. **Pick a layer** in the *Carte :* menu above the map. Each layer colours the map by one figure, in exactly the colours of the legend:

   | Layer | Colour shows | Read it as |
   |---|---|---|
   | Risque de churn (T1) | share of customers in the national top 5 % of churn probabilities | darker = more customers about to leave |
   | Score global | share of customers whose global score is under 65 | the cahier's map: green < 10 %, yellow 10–20 %, orange 20–35 %, red ≥ 35 % |
   | Score QoE (T3) | mean QoE /100 (of the chosen usage) | red = bad experience, green = good |
   | Contacts techniques (T2) | technical contacts per 1,000 customers over 90 days (observed family, or the T2 probability when unknown) | darker = more network complaints coming |
   | Réclamations | observed complaints per 1 000 customers since January | darker = more complaints |
   | Score réseau | mean network (QoS) score of the sites /100 | red = bad network |
   | Dégradation radio | share of busy hours with a degraded site | darker = congestion at peak time |
   | Incidents | incidents per site, last 30 days | darker = more outages |
   | Technologies (5G) | share of sites with 5G | darker = more 5G |

   Grey (**n.é.**, *non évalué*) means no data for that zone. It is never shown as 0.
2. **Click a gouvernorat.** The map zooms in, shows its délégations and its sites (dots), and the right-hand sheet explains the zone:
   - its figures next to the national ones;
   - the dominant network cause;
   - the likely contact reasons;
   - the sites to fix first;
   - the customers to treat first;
   - the trend against the previous month, the degraded KPIs, the recurrence, the period and the data sources;
   - **Créer une action** (a task for a team, followed in *Actions › Actions créées*) and, if downloads are allowed, **Exporter les clients**.
3. **Click a délégation, then a site.** The site sheet adds:
   - busy-hour degradation;
   - incidents and their minutes;
   - the root cause (RCA) and the technologies;
   - a red badge when the site is in the top 3 to fix in its gouvernorat;
   - its degraded KPIs and recurrence;
   - **Simuler la réparation:** the QoE, the customers at risk and the departures avoided if the site were fixed (an estimate).
4. **Read the line *Chiffres clés · …*** above the cards. It tells you which zone the five figures cover.
5. **Comparer** opens two gouvernorats side by side (or one gouvernorat on two months).
6. **The table under the map** lists the 50 customers to treat first in the current zone. Click a token to open the customer.

Go back up with the **‹** button, the breadcrumb (*Tunisie › Kasserine › …*) or the browser's back button.

## Client (one customer)
Open it from a table, the search or the agent. **Retour** (top left) goes back to where you came from.
- **Conseil commercial** (the first card): the approach as a badge (for example **Ne rien vendre**, rule A1), the offers with their reason, what to say and what not to say.
- **Score client global:** the score /100 = 0,4 × behaviour + 0,2 × network (QoS) + 0,4 × experience (QoE), its grade, its trend against October, and the QoE per usage (voice, browsing, video).
- **Risque de churn en octobre (T1):** the probability and the customer's rank ("Top 0,9 %"). *Pourquoi* lists the factors that raise (↑) or lower (↓) the risk.
- **Prochain motif de contact probable (T2):** the most likely typology code (e.g. `RET634 · Lenteur`) and the top 3 with probabilities.
- **Score QoE (T3):** the score /100 with its grade. The bars show how many points each parameter costs; the table gives the measured value, the sub-score, the weight and the points it earns.
- **Site principal:** the state of the site that serves the customer.

**How a sales adviser reads it:**

| What you see | What to do |
|---|---|
| Technical reason (RET…) **and** QoE < 65 | Sell nothing. Acknowledge the problem, offer a gesture, and flag the site to the network team (rule **A1**) |
| Cancellation reason (RES…) | Hand over to the retention team first (**A2**) |
| Commercial reason (REC…: balance, bill) | Settle the request and offer a gesture, then make an offer (**A3**) |
| QoE < 65 without a technical reason | Reassure about the network before any offer (**A4**) |
| No blocking signal | You can sell (**A0**). Ask the agent "Quelle offre proposer à MSI_… ?" for offers O1–O6 |

## Actions
Ranked lists. Each one shows **the rule it uses** in a grey box above the table. Narrow it with the gouvernorat menu; the tab and the gouvernorat are kept in the address bar.
- **Qui appeler en premier:** the call list. Priority = net churn probability × value rank × (1 + G), with G = 1 if QoE < 50, 0.5 if 50–65, 0 otherwise: a bad experience we can fix makes the call more useful. The header shows how many churners the list is expected to contain.
- **Quels sites réparer:** sites ranked by the value a repair can save (net churn × value of the customers with QoE < 65) × (1 − QoS/100) × (1 + recurrence weeks / 4), each with its cause and a suggested network action. The product and segment filters do not apply here: a site serves all its customers.
- **Quel segment cibler:** segments built from what customers do (new, complained, bad QoE, falling top-ups, loyal high value), never from the churn score; ranked by value at risk, with a suggested campaign.
- **Actions créées:** the actions created from the map, the network plan or the agent. Change the status (à faire, en cours, fait) as you go.

**Télécharger la liste (CSV)** appears only when downloads are allowed on the server; otherwise the data stays in AWS and there is no button.

**Filtrer** (above every table): pick a column, then the values. Categories (segment, offer, gouvernorat, cause, status…) show a checklist with counts; numbers (risk %, QoE, value, priority, degradation %) take a condition such as *au moins* or *entre*; tokens and site codes take text. Filters combine, the count on the right shows how many rows are left, and **Effacer** removes them all.

Hover the **ⓘ** next to a column title to see what it means (priority, value P0–P100, cause, n.é.).

## Réseau
- **Zones dégradées et plan:**
  - choose *Jour*, *Semaine* or *Mois*;
  - the monthly summary per region gives degraded sites, impacted customers and the trend;
  - the **curative plan** uses the same site priority as Actions, each with an action; the repair simulation uses the churn gap measured in the history between degraded and comparable healthy sites, with its 95 % interval;
  - **Simuler** estimates the effect of fixing the first 1–20 sites (QoE, customers at risk, departures avoided). Each row has **Créer une action**.
- **Prévisions et événements:** the weekly degradation, observed then forecast with its uncertainty band, for Tunisia, a gouvernorat or a site. Grey bands mark events (Ramadan, World Cup, summer season, school start, end-of-year holidays), and a table compares degradation before, during and after each one. Future events are marked *à venir, anticipé*.

## Suivi client
- **Réclamations:**
  - volumes by family (technical, commercial, cancellation) per 1 000 customers;
  - the ranking by gouvernorat;
  - the customers who repeat: **multi-complainants** (3 calls or more for the same type in a month) and **unresolved** (same typology two months in a row or more).
- **Activation:** new customers (≤ 3 months) by month of activation, and **abnormal starts** with their reason: very low use in the first month, a complaint within 20 days, or QoE under 45.
- **KPI CX prédictifs:** complaint rate, repeat rate and churn rate, predicted against observed, with the forecast interval and the gap for the last month.

## Comparer
Two gouvernorats side by side (risk, global score, QoE, QoS, complaints, network), or **Deux périodes** for one gouvernorat (October against November). The less favourable value is in red. The filters at the top apply.

## Méthode & modèles
- How well each model does on held-out data: T1 PR-AUC, T2 weighted F1 against the "always RET632" baseline, T3 correlation with November churn.
- The global score formula and its grid, and the definition of churn.
- The **data quality report**: rows, missing values, duplicates and join rate for each source, along the chain customer → site → cells → délégation → gouvernorat.
- The QoE formula: each parameter, its weight, the "good" and "bad" thresholds, and why it is there.

Check this page before you base a decision on the numbers.

## Agent CX
Ask in French. The panel suggests questions for the page you are on (a customer, a zone, the network plan…). The agent only uses figures computed by the app; each answer is a few short bullets, then **D'après : …** names the data it used. The small dot at the right of that line shows the mode on hover: green = Amazon Bedrock (Nova Lite), amber = rules without a language model (test setups only).

When the answer involves a page (open a customer or a site, zoom the map, compare two zones, open the network plan), the agent **does it straight away**: the card at the top of the reply says *Fait automatiquement* and **Revenir** takes you back. Creating an action changes data, so that card waits for **Confirmer** (or **Annuler**), as the cahier des charges asks.

| You want | Ask |
|---|---|
| Today's call list for your shop | « Qui appeler en premier pour PDV_… par valeur ? » |
| Advice for one customer | « Quelle offre proposer à MSI_… ? » |
| Why a zone is red | « Pourquoi Kasserine est rouge ? » |
| Sites to fix | « Quels sites réparer en premier à Gafsa ? » |
| A shop's overview | « Résumé du point de vente PDV_… » |
| How QoE is computed | « Comment est calculée la QoE ? » |
| Two zones side by side | « Compare Kasserine et Sfax » |
| The effect of repairs | « Simule la réparation des 5 premiers sites à Gafsa » |
| A task for the network team | « Créer une action sur Z42_0012 » |

## Five typical sessions
1. **Morning in a boutique:**
   - Ask the agent for the call list of your `PDV_…`, sorted by value at risk.
   - For each customer, ask "Quelle offre proposer à MSI_… ?".
   - Before calling, open the customer to check the T2 reason and the QoE.
2. **A customer is on the phone:**
   - Search their token (Ctrl K) and read the three cards.
   - Follow the A0–A4 table above before offering anything.
3. **Weekly network meeting:**
   - Carte → *Dégradation radio*, then click the darkest gouvernorats.
   - Actions → *Quels sites réparer*, then export the list (CSV on the server).
4. **Planning a campaign:**
   - Actions → *Quel segment cibler*.
   - Ask the agent "Quels segments cibler ?" to see the numbers behind each segment.
5. **Explaining a red zone to a manager:**
   - Ask the agent "Pourquoi … est rouge ?": the map zooms in by itself.
   - Use the site sheet to show the cause.

## Limits
- **Freshness:** BSS data stops in October 2026. SmartCare runs from 12/11 (voice) and 22/11 (data) to early December. Radio KPIs run to early December.
- **Coordinates:** site positions are rounded to about 1 km, so a site near a border can appear in the neighbouring délégation.
- **Money:** amounts are scaled by a secret factor. The app shows ranks (value percentile P0–P100), never dinars.
- **Correlation, not causation:** a churn factor or a low QoE is an association. It suggests where to look; it does not prove why a customer leaves.

## When something looks wrong
| You see | Meaning | What to do |
|---|---|---|
| Red banner **Données momentanément indisponibles** | the app can't reach its data service | wait: it reconnects on its own. Otherwise ask whoever runs the app to restart the API |
| Grey zones (n.é.) | no data for that zone or filter | widen the filters (product, segment) |
| Agent replies with an error in mode `bedrock` | Amazon Bedrock didn't answer | retry. The agent never invents an answer without the model |
| A token is "introuvable" | not in the current tables | check that the whole token was pasted, or reset the product and segment filters |
