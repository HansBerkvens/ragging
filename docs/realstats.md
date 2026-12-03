---
source: realstats
organisation: Realstats B.V.
role: Data Scientist
period: 2025-12 to 2026-12
type: job
---

# Realstats: Data Scientist (December 2025 to December 2026)

## Role and company at Realstats

From December 2025 to December 2026 I worked as a data scientist at Realstats B.V. in Amsterdam. Realstats builds data products for the Dutch housing market: rent and sale price models, client web apps and data deliveries. Its clients are businesses (B2B): investors, brokers and letting agents, housing corporations, municipalities, developers and data buyers.

Realstats had two people when I joined, and I was its only data person for my first nine months. An intern joined in September 2026 and a new data scientist in October 2026. I handled all data work except hosting: the listing pipelines, the machine learning models, the client web apps, the API, data deliveries, data quality and technical questions from clients.

## Shared code package and pipeline refactor at Realstats

At Realstats I created the company's first shared Python code package and refactored the data pipelines around it. Each script used to carry its own copy of the business rules and wrapper classes, and the copies had drifted apart, so two pipelines could apply different values for the same rule. I installed an editable package in the codebase and moved the business rules and wrapper classes into it. The package grew to 15 folders of reusable code that every pipeline imports, so an improvement to one function reaches every pipeline.

Two examples of the shared code are the BAG address-matching code, which went through several iterations, and the MongoDB data handler wrapper. (The BAG is the Dutch national register of addresses and buildings.) The data handler often returned a batch of 101 rows on a much larger query, without raising an error. I spotted the pattern and added a retry for calls that fail or return a batch that looks incomplete.

I refactored 7 pipelines one at a time, over about three months alongside my other work. I split each pipeline into small functions with one task each, wrote a docstring for every function and collected the calls in `main`, so a reader can follow the pipeline steps top to bottom. After each pipeline I reran an old project and compared the output. Where the results differed, I traced the cause: a bug in my code, a bug in the old code, or two scripts that interpreted a rule differently.

## Local development setup at Realstats

The Realstats pipelines run on a platform server that needs a package you can't install locally. For local development, each pipeline had one notebook that combined all its scripts, with notebooks of 2,000 to 3,000+ lines, and developers had to copy every fix between the notebook and the script that gets uploaded. I replaced the notebooks with the scripts themselves: a try-except `ImportError` block lets each script detect whether it runs locally or live on the platform. Developers then debug in the same file they upload, which makes fixes faster and stops copies from drifting apart. Each pipeline went from five copies to four: local script, git, development environment and live environment.

## Rent price model (ERV) at Realstats

At Realstats I rebuilt the rent price model, called the ERV (estimated rental value): a LightGBM machine learning model that predicts the market rent of a Dutch home. I started by studying LightGBM: how it works, what it does well, where it fails and what good practice looks like. Three things improved the model, in order of impact: feature engineering, hyperparameter tuning and data quality.

Keywords: machine learning, LightGBM, predictive modelling, gradient boosting.

### Feature engineering and tuning for the Realstats rent model

For the Realstats rent model (ERV), I used living area as a numeric feature instead of in buckets, so the model can tell a 31 m² home from a 39 m² one. I built features that give the model one strong split, which gradient boosting handles best. The feature `outside_space` is true when a home has a garden or a balcony. The feature `apartment_with_balcony` came from a hunch that a balcony matters more for an apartment than for a house. LightGBM can find that interaction on its own, but only when the split on balcony or on apartment is strong enough to be chosen first.

For hyperparameter tuning, I retuned the hyperparameters and checked that the best values didn't sit at the boundary of their search range.

### Data quality work for the Realstats rent model

To find the data problems behind the rent model's errors, I sorted its predictions from worst to best and studied the worst ones. That exposed flaws in the Realstats listing data: garage boxes listed as apartments, swap and anti-squat (anti-kraak) listings at €200 a month or less, and rooms listed as apartments with the floor area of the whole property. I found the garage boxes and rooms with a text parser on the listing descriptions. I excluded non-market listings (garage boxes, anti-squat and swap deals) from training as outliers. Rooms kept property type room, and the rent model excludes them as well. Many listings also lacked their garden, balcony, garage or storage flags while the description mentioned them, which led me to write a description parser.

### Results of the Realstats rent model

On the same test set, the Realstats rent model (ERV) improved as follows. The median absolute percentage error fell from 16.1% to 6.6%, the mean absolute percentage error (MAPE) from 18.3% to 9.9%, and the mean absolute error (MAE) from €342 to €170. The newest version, measured later on a newer test set, has a median error of 5.75%, a MAPE of 10.26% and an MAE of €167.

Absolute percentage error at the 10th, 25th, 50th (median), 75th and 90th percentile:

- Inherited model: 2.9%, 7.3%, 16.1%, 28.9% and 43.8%.
- My retrained model, on the same test set: 1.1%, 2.8%, 6.6%, 13.2% and 21.8%.
- Newest version, on a later test set: 0.92%, 2.4%, 5.75%, 12.34% and 24.21%.

The newest version has a better median and a worse 90th percentile (24.21% against 21.8%), because unusual listings sit in the tail. That is why its MAPE is higher while its median is lower.

### How the Realstats rent model is evaluated

I use the median error as the headline metric for the Realstats rent model. Rent data contains listings that say little about the model: a home let at 30% of market price, rents held down by the WWS points system (the Dutch rent regulation system), room listings that carry the details of the whole property, and deals such as a low rent for a year in exchange for renovating the home. A few of those push up the average error, while the median shows how the model does on a normal home.

The rent model was retrained periodically, so the figures vary per retrain. It trains on listings from January 2024 up to two months before training, with time-windowed cross-validation, and it is tested on the most recent month.

## Sale price model (AVM) at Realstats

At Realstats I built the sale price model, an AVM (automated valuation model) that predicts the sale price of a Dutch home from listing data. I built it by adapting the rent model's LightGBM pipeline to sale listings. My first version reached a median absolute percentage error of 6.00% and a MAPE of 8.00%. The sale model was retrained monthly and tested on the most recent month of data, and my version stayed close to those figures across new months.

From September 2026 I supervised an intern who worked on the sale model's accuracy and data retrieval. Under my supervision she brought the median error to 5.4% and the MAPE to 7.00%, measured on a later month than my figures. Both the rent model and the sale model ran in the Realstats web app.

Keywords: machine learning, LightGBM, predictive modelling, gradient boosting.

## Daily listing pipeline at Realstats

Realstats received rental and sale listings every day from its main data supplier, a large Dutch rental platform. The daily ETL pipeline ran in five steps:

1. The supplier uploaded a file to its cloud storage.
2. A transfer pipeline copied the file to the Realstats Azure Storage and started the cleaning flow.
3. The cleaning flow downloaded the file and applied basic cleaning.
4. The flow stored the first 15 pictures of each listing on the data platform and replaced the image URLs with the stored copies. The cap of 15 avoids storing all 100+ pictures of a listing.
5. The flow uploaded the cleaned data to the data warehouse.

## Data validation checks and alerts at Realstats

While refactoring the Realstats listing pipeline, I found that its basic cleaning let a lot through: apartments of 1 m², an apartment with 70 rooms, a house priced at €2,000. I used the shared business rules to set stricter requirements and added flags for suspicious listings. The pipeline flagged most listings that broke the requirements instead of dropping them. I received an email with the flagged listings and went through them at a quiet moment each week to take the right action. One flag fired when the rent was below €5 per m², which often meant an anti-squat or swap deal. The flags caught about 1% of incoming listings. Deleting or adjusting a flagged listing wasn't always right, because some were valid transactions.

Separately, about 3% of listings had a BAG ID that didn't match the address, mostly because the supplier didn't deliver the house number addition. The team's rule filtered those listings out.

## Recovering missing listing images at Realstats

For most of 2025 and about three months of 2026, many scraped sale listings reached Realstats without images. I traced the cause to the supplier's web scraper, which read the wrong div from the web page, and offered the fix to the supplier, who implemented it.

To fill the gap, I wrote my own web scraper. Its first run, in March 2026, checked more than 140,000 listings and recovered more than 2 million images. In October 2026 I ran it again on a backfill of 270,000 listings. I skipped about 80,000 listings older than a year, because they always returned an error page. About 30,000 of the rest came back with pictures, which gave over 1 million images. In total I checked more than 300,000 listings and recovered more than 3 million images.

The Realstats web app shows a copy of each listing ad, built from the description, pictures and property details. Before the recovery the pictures widget was often empty; afterwards most pages showed pictures.

## Floor plan image classifier at Realstats

Realstats clients saw only part of a listing's pictures and asked to always see the floor plans. The supplier had no convenient way to provide them, so on my own initiative I built a computer vision model: an image classifier based on a pretrained ResNet-18, fine-tuned in PyTorch. I hand-labelled about 1,000 images and used a stratified train/test split, so each class appeared in the same proportion in both sets. On a separate set of 200 hand-labelled held-out images, floor plan detection made no errors.

The classifier sorts listing photos into seven classes: exterior_other, exterior_house_garden, exterior_balcony, interior_bathroom, interior_other, other_map and other_garbage. Floor plans were the priority, and floor plan detection is the only output that ran in production. The other classes reach decent accuracy, but I didn't optimise them.

The model ran daily in production, finding floor plans and uploading them to the platform's image storage. In October 2026 it processed images for more than 40,000 listings and found at least one floor plan in 28,000 of them: 112,000 floor plans that would otherwise not show up in the data.

Keywords: machine learning, deep learning, computer vision, image classification, PyTorch, transfer learning.

## Description parser at Realstats

The main data supplier's upload form requires almost nothing, so many fields in the Realstats listing data stayed empty while the listing description stated them. I wrote a rule-based text parser in Python that reads the description and fills in:

- garden, balcony, garage and storage flags
- property type studio or room
- anti-squat (anti-kraak) and apartment complex
- furnishing type, which was in development

The parser corrected at least one amenity for over half of the listings, and it overwrote garden and balcony in more than a third. I hand-checked a sample of about 50 listings and every amenity write was correct. Multi-unit and anti-squat detection give false positives more often. The cleaner data fed the rent model and gave part of its last accuracy points.

## Realstats API

A large Realstats client wanted its data through an API instead of file deliveries. With a background in econometrics, I delivered the REST API on deadline together with an external developer, who set up the hosting and guided me, and the API won the client. After that I maintained it: I added endpoints at the client's request, monitored the pipelines behind it and acted as the client's technical point of contact.

The Realstats API is a containerised Python API on Azure Container Apps behind Azure API Management. GitHub Actions CI/CD runs on every push to the develop branch that touches the API or the shared package: it runs the tests, builds the container image, pushes it to the container registry and deploys it.

The endpoints serve:

- all available sale listings from a major Dutch listings site, updated daily
- the WOZ value (the Dutch municipal property valuation) of a property, by BAG nummeraanduiding ID, BAG verblijfsobject ID, or postal code with house number and addition
- the same for registered sale transactions from the Kadaster (the Dutch land registry)
- an estimated sale price from a basic AVM that uses public data only: location (municipality, district and neighbourhood), size from the BAG, WOZ value and energy label; this basic model is separate from the listing-based sale model
- a rent estimate from the rent model (ERV)
- a downloadable WOZ dataset

Estimates and lookups read the data live on each call, and the API streams the datasets as files from Azure storage. One client used the API and retrieved the available listings every day.

## Client web apps at Realstats

At Realstats I worked on three client web apps with dashboards: HPD, Referentiescan and WMR. I built Referentiescan and wrote all its pipeline code. I inherited HPD and WMR with their code and rewrote most of it; their concepts already existed. All three work the same way: the client fills in a form and clicks Start, a Python pipeline on the data platform runs and writes the results back, and the app shows them on a detail page with a map, tables and an export. I set up the pages, forms, maps and tiles in the platform's dashboard builder.

### HPD rent price dashboard at Realstats

HPD (Huurprijs Dashboard, Dutch for rent price dashboard) is a Realstats web app that tells a landlord, letting agent or investor what rent a home should get. Clients enter one home through a form, or many at once through an Excel upload. The app looks up the address in the BAG and runs three steps side by side: the rent model, the WWS points and a search for the 10 most comparable rental listings. Clients get the predicted rent, a second estimate from the references that recalculates when they remove one, the WWS points and maximum legal rent, the references on a map and in a table, a rent trend chart and a PDF report.

From March 2025 to 1 October 2026, HPD handled 2,903 single runs (about 150 a month) and 197 batch runs. In 2026, 29 users ran it. These counts start before I joined.

### Referentiescan property comparison app at Realstats

Referentiescan is a Realstats web app I built that shows comparable rented, sold and for-sale homes for one address. The client enters an address, with optional details. The app adds the WOZ value and energy label, then runs four searches at the same time: rental and sold homes nearby (100 candidates of each, ranked by similarity), sale prices from the land registry, homes for sale now, and the home's own listing history. Clients get 20 rental references, 10 to 20 sold references, 10 homes for sale, summary tiles, eight filters, tabs with a map, and an Excel export with three sheets.

I created Referentiescan in July 2026, and the first client project ran on 31 July. By 4 November 2026 clients had run 283 projects.

### WMR housing market research app at Realstats

WMR (Woningmarkt Research, Dutch for housing market research) is a Realstats web app that shows the whole housing market in an area. Clients choose an area (a municipality, districts or a shape drawn on the map), a living-area range and optional filters. The app collects every matching rental and sale listing, going back at most 4 years and keeping up to 500 of each type, then adds WWS points and land-registry prices. Clients get tabs for sale, rental, map and new-build projects, and an Excel export with prices indexed to a month they choose. Where Referentiescan finds the closest matches to one home, WMR covers a whole area.

Since October 2024, 80 users have run 1,223 projects in WMR, and from July to 4 November 2026 it fetched 12,075 land-registry prices. The project count starts before I joined.

### Rewrites and speed improvements in the Realstats web apps

In April 2026 I rewrote the HPD pipeline as one task file per step (1,330 lines, from a live notebook of 3,190 lines in 12 cells), and the WMR pipeline the same way (581 lines, from 2,114 lines in 15 cells).

In August 2026 I built one comparable-homes search that HPD and Referentiescan share. In September I made it faster: a 200-home batch went from 1,414 seconds, past the platform's 600-second limit, to 206 seconds. I ran old and new back to back on real inputs, and they picked identical listings.

I also restructured the HPD flows to run the WWS points, the rent model and the reference search side by side, and replaced the WWS step with a new engine on the 2026 points table. I compared old and new on 300 real requests.

### New data sources in the Realstats web apps

I added a third reference set to Referentiescan: homes for sale now, from a daily copy of sale listings, scored the same way as the other references.

I built the task that loads new-build projects into WMR: 1,095 projects and 32,885 units at the last run.

### Land-registry data and the invisible housing market

After Realstats subscribed to land-registry data from the Kadaster, I loaded the 1,095,582 deeds from the monthly export into the web apps and matched deeds to listings, so a later resale can't attach to an older listing.

With that data I analysed the 50,000 most recent deeds: 49.3% belong to a home that never appeared in the listings, and 8.9% to a home listed outside the sale window. That means 58% of sales are missing from the app's sale table. I built a national table of those deeds on the test environment.

## AI tooling for the Realstats data platform

At Realstats I built AI development tooling: Claude Code agents and skills that work through the data platform's API to build, deploy and connect data pipelines and configure dashboard widgets. Platform configuration took up to 2 hours of repetitive, error-prone work per task; with the tooling it took under a minute. The intern and the new data scientist used it too.

## Data deliveries and client contact at Realstats

About 5 to 10 Realstats B2B clients received data deliveries, each with its own frequency and content. Some got rental listings in Amsterdam, some got all sale listings per day, week or month, and one real estate agent got an analysis of their share of the homes sold in an area. I automated these recurring deliveries and added daily monitoring that reports failures the same day.

I was the technical point of contact for Realstats clients: calls, requests and technical questions. My manager handled the business contact and demos.

## Supervising an intern and handing over at Realstats

From September 2026 I supervised an intern at Realstats who worked on the sale price model (AVM). I discussed her plans with her, added suggestions, guided her through our systems, and helped her analyse the output and find gains in speed and accuracy. Under my supervision she brought the median error from 6.00% to 5.4% and the MAPE from 8.00% to 7.00%.

From October 2026 I handed over my work to a new data scientist, with the aim of setting her up to succeed.
