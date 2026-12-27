# Five Near You: local vets and pet shops fund the pets people scroll past

**Subtitle:** RM 50 a month supports five rescue pets in your own state. The AI runs on the visitor's own device, so there is no model server to pay for.

## The problem

Some rescue pets get far more looks than others. In the PetFinder.my adoption data, 41.7% of pets in the lowest fifth for predicted photo attention were still not adopted after 100 days, compared with 12.7% in the highest fifth. This is an association in past listings, and I am not claiming the photo is the cause.

If sponsors choose pets one at a time, the same popular pets are likely to be funded first. I wanted a way to raise money that also reaches the others.

## What I built

Five Near You is a website where vets and pet shops sponsor pets in their own state, five at a time, for RM 50 a month.

1. The sponsor enters a state and a monthly budget.
2. The site fills the budget with groups of five local pets. Each group mixes pets likely to get more and less attention.
3. The sponsor pays for whole groups and does not pick favourites. Every pet gets the same RM 10.

States with too few pets for a group of their own go into a shared pool that any sponsor can fund once their local groups are covered.

Rescuers can add a pet with a photo. The photo is scored on their own device and is never uploaded. The rescuer sees the score and sponsors never do.

## Who pays and how the money reaches rescuers

Vets and pet shops pay. In return, their name appears on each pet they fund, in front of people nearby who are looking for a pet. Those people will soon need food, vaccinations and a vet, which is a practical reason for a local business to pay every month.

The money reaches rescuers as credit towards each pet's bill at a partner clinic. I first planned to send cash to every rescuer, but the fees made that a poor choice, as the cost section shows. A clinic is never paid from its own sponsorship.

**What is simulated:** all payments, sponsors, clinics and payouts. The pets in the demo are fictional, with CC0 stock photos and made-up scores. Only photos added by a visitor are scored by the model.

## The model

The model predicts the Pawpularity score of a photo, which PetFinder.my derived from page views. I used a frozen DINOv2-small network (Apache-2.0) and trained a small scoring layer on 9,912 photos.

I used five folds and kept near-identical photos in the same fold, so no copy of a test photo is seen in training.

| Model | Error (RMSE) | Rank correlation |
|---|---|---|
| Guess the average | 20.59 | none |
| The 12 photo flags | 20.61 | 0.00 |
| DINOv2-small and ridge | 17.87 | 0.46 |
| DINOv2-small and SVR | 17.65 | 0.49 |
| **DINOv2-small and random features (used)** | **17.72** | **0.48** |

The SVR is slightly better, but it would need to send a stored vector for each training photo to every visitor. The version I used holds only learned weights. I also tested a blend of five larger models. In an earlier run it reached 17.15 against 17.64 for the version I used, which is too small a gain for a model that could not run in a browser.

**Where it goes wrong.** The model is weak on single photos. Given two photos, it picks the higher-scoring one 67% of the time. It pulls predictions towards the middle, and photos scoring above 80 are predicted at 54 on average.

This is why the model never sets a price, ranks pets in public or judges a pet. It only helps mix the groups, where one wrong guess matters less.

**Does mixing help?** I built groups from held-out predictions and checked them against the real scores. Groups of five came out 12% more alike than random groups. That is a modest gain. Most of the fairness comes from sponsoring in groups, and the model makes the groups more even.

## Does it fund overlooked pets?

There is no real sponsor data, so I simulated one month. The number of pets in each state and their predicted scores come from the data. The sponsors, a median budget of RM 150 and a preference for eye-catching pets are my assumptions.

| Simulated sponsors | Plan | Raised | Overlooked pets funded | Pets funded outside the four largest states |
|---|---|---|---|---|
| 20 | Pick your own | RM 3,776 | 19.7% | 18.6% |
| 20 | Five Near You | RM 3,545 | 28.9% | 25.1% |
| 60 | Pick your own | RM 10,373 | 78.7% | 45.7% |
| 60 | Five Near You | RM 9,761 | 80.0% | 54.4% |

The benefit is largest when there are few sponsors, which is where any new service starts. It has a cost: groups raise about 6% less with 20 sponsors, because budget left under RM 50 is not spent. With 150 sponsors, almost every pet is funded under both plans.

## Running cost per 1,000 users

| Per 1,000 monthly users (simulated) | 1% sponsor | 2% sponsor | 6% sponsor |
|---|---|---|---|
| Raised | RM 1,818 | RM 3,545 | RM 9,761 |
| Hosting and model | RM 0 | RM 0 | RM 0 |
| Payment fees | RM 64 | RM 124 | RM 344 |
| Payouts to 14 clinics | RM 110 | RM 114 | RM 129 |
| **Kept for pets** | **90%** | **93%** | **95%** |
| Kept if each rescuer is paid separately | 34% | 37% | 44% |

The site is static files, and Cloudflare Pages does not charge for static requests. The model is a 25 MB file, compressed to 18 MB for download, and it is only downloaded when someone adds a photo. Shrinking it to 8-bit weights changed scores by about 1 point on average and barely changed the error.

Payment fees are Stripe Malaysia's published prices on 26 December 2026. The share of users who sponsor is a guess, so I show three. The table assumes one partner clinic in each state. It leaves out staff time and the small server a real service would need for accounts and payments.

## Safeguards

The demo limits budgets, file types, file sizes and the number of added pets, and rejects a photo that has already been added. These checks run in the page, so a determined person could get around them.

A real launch would need the following on a server:

- business registration checks for sponsors
- rescuer checks through existing PetFinder.my accounts
- limits on how many pets one account can add
- clinic confirmation that care was given before credit is paid

Because every pet receives the same amount, a rescuer gains nothing by trying to trick the photo score.

## Limitations

- No real sponsor has used this. A small trial with a few clinics in one state would be the right next step.
- RM 10 is a contribution towards care and will not cover a full treatment.
- The listings are old and mostly from Selangor and Kuala Lumpur, so results for small states rest on few pets.
- The starter data is for non-commercial use, so PetFinder.my would need to approve using this model in a paid service or retrain it on its own data.

## Links

- Live demo: https://five-near-you.pages.dev
- Code: https://github.com/speyyman/five-near-you
- Notebook: attached
- Video: https://youtu.be/B07hZHNCSaw
