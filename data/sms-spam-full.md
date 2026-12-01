# Full SMS Spam Collection corpus

Prepared from the UCI SMS Spam Collection archive.

- Output: `sms-spam-full.tsv` (5,574 `label<TAB>message` rows)
- Spam/ham: 747 spam / 4,827 ham
- Source: https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- Source SHA-256: `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3`
- Original file: `SMSSpamCollection`
- License: UCI lists [CC BY 4.0](https://archive.ics.uci.edu/dataset/228/sms+spam+collection);
  the original corpus README requests attribution and is provided 'as is'.

Malformed and empty lines are skipped. The demo deduplicates repeated message
texts at load time before splitting.

Please cite: Almeida, T.A., Gómez Hidalgo, J.M., and Yamakami, A.
2011. *Contributions to the study of SMS spam filtering: new collection and
results.* ACM DOCENG'11.
