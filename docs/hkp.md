---
source: hkp
organisation: hkp///RemuNet B.V.
role: Data Analyst
period: 2022-04 to 2024-10
type: job
---

# hkp///RemuNet: Data Analyst (April 2022 to October 2024)

## Role and company at hkp///RemuNet

From April 2022 to October 2024 I worked as a data analyst at hkp///RemuNet B.V. (hkp), alongside my Master. hkp///RemuNet produced remuneration market reports for clients in several industries. Clients submitted their pay data, and we summarised the market and showed each client where it stood against that market.

The company had about 10 people, with 3 to 6 in the data analytics team. I started at 2 days a week and grew to 3 and then 4 days within the first year. Within a couple of months I was one of the strongest Excel users in the company, and I became a key member of the team. After two years I was one of the most experienced employees and led projects myself.

## Compensation benchmarking studies at hkp///RemuNet

At hkp///RemuNet I delivered compensation benchmarking studies, also called salary or pay benchmarks, for industries including aviation and legal services. Each study ran from the clients' remuneration data to a market comparison report that showed each client its position in the market. I did most of the analysis in Microsoft Excel, and VBA code turned the Excel data and a PowerPoint template into the final report.

## Data cleaning and outlier detection at hkp///RemuNet

At hkp///RemuNet I built tools to check the quality of client pay data before it went into a benchmark. First I built Excel dashboards that showed outliers in the client data, and later I automated the checks in a Python script. The checks flagged reporting errors, compensation anomalies and unusual salary or bonus movements.

One example: the Python script caught many employees who were graded one level too low, such as people in their 5th year still labelled as 4th-year. Left in, they would have looked far above the market for 4th-year employees.

## Web scraping the client portal at hkp///RemuNet

At hkp///RemuNet I built a web scraper that cut an annual data extraction from 50 hours to 1 hour. Clients saw their data in an online portal, and our presentations had to show the same figures. Our own data file could be edited, so we took the live figures from the portal itself. Without access to the portal's back end, the team downloaded every file by hand, one by one. That work was dull and error-prone, so two people did it to catch each other's mistakes. My scraper automated the downloads and removed those manual errors. I backtested it against the files from the previous two years, and it matched every one.

## Report automation at hkp///RemuNet

At hkp///RemuNet I wrote new VBA code that builds the benchmark reports in PowerPoint from the Excel data. The company grouped its clients into networks. A network is close to an industry, but airlines, for example, had separate networks for low-fare and flag-carrier airlines. Generating the reports took up to 2 hours per network, for networks in 3 main industries. With my code it took 30 minutes per network.

The old macro was password-protected and nobody knew the password, so nobody could change it. It copied a range of cells, pasted it into the PowerPoint template as a picture, and moved and resized it with offset and scale parameters that had no clear meaning, so people tuned them by trial and error. My code pastes a chart or image at x and y coordinates and sets its width and height. You find those four values by pasting a sample chart into the template, placing and sizing it by hand, and copying the numbers from PowerPoint's picture properties. I also added error handling and retries, because the old macro crashed often.
