DFC2023 Track 2 leave-city-out split, written by src/data/make_splits.py.
Buffer between parts: footprints at least 256 m apart (one tile).
Cut along each city's longer UTM axis; 'train' is the low side (west or south).
Targets: <City>_train.txt (local-train half, E1) and <City>_test.txt (all scoring).
Sources: source_train.txt (E2 training), source_val.txt (monitoring only).

city        role     tiles  train test/val dropped  cut
NewYork     target     108     42       42      24  x = 585020 m
Barcelona   target      90     36       36      18  y = 4581805 m
Rio         target      93     36       36      21  x = 686978 m
SanDiego    target     108     36       36      36  y = 3620722 m
Brasilia    target     246    112      114      20  x = 189967 m
Berlin      source     566    460       55      51  y = 5817344 m
Copenhagen  source     216    180       18      18  x = 345345 m
Portsmouth  source     151    120       13      18  y = 5627849 m
NewDelhi    source     131    131        0       0  whole
Sydney      source      34     34        0       0  whole
SaoLuis     source      30     30        0       0  whole
SOURCE      all               955       86
