* Coded: Adam Suski 10.06.2022
* Based on: Poncelet et al. - 2017 - Selecting Representative Days for Capturing the Implications of Integrating Intermittent Renewables in Generation Expansion Planning Problems
* Description: MILP optimization apprach to select typical days from the multivariate hourly time series

* Version with multi-zonal input
* BiH copy of OptimizationModel_Alb.gms: only the input file name changed (Alb file pointed to OptInput_GE).

SETS
   b         'Set of bins' 
   c         'Set of duration curves '
   d         'Set of potential representative days '
   m         'Set of medium-term periods '
   p         'Set of original time series'
   t         'Set of time steps'
   s         'Set of seasons'
   z         'Set of zones'

;

PARAMETERS
TS(s,d,t<,c,z)      'Original values of the parameters'
A(c,b,s,d)        'Share of the time of day d during which the lowest value of the range corresponding to bin b of duration curve c is exceeded'
L(c,b,s)          'Share of the time during which the values of a time series with corresponding duration curve c exceed the lowest value of the range corresponding to bin b'
N                 'Number of representative periods to select'
Bins(c,b,s,z)       'Values of the bins for different time series'
d_s(s)            'Number of days within the season'
;


VARIABLES
error(c,b,s)      'Error in approximating duration curve c at the bottom of bin b'
objective
;

POSITIVE VARIABLES
error1(c,b,s)      'Auxillary error variable to linerize absolute value'
error2(c,b,s)      'Auxillary error variable to linerize absolute value'
;

INTEGER VARIABLES
w(s,d)            'Weight assigned to day d, i.e., the number of times the representative period is assumed to be repeated within a single year'
;


BINARY VARIABLES
u(s,d)     'Binary selection variable of day d'
;

$onecho > gdxxrw.in
set=s                       rdim=1 cdim=0 rng=SETS!E2
set=z                       rdim=1 cdim=0 rng=SETS!F2
set=d                       rdim=1 cdim=0 rng=SETS!D2
set=b                       rdim=1 cdim=0 rng=SETS!A2
set=c                       rdim=1 cdim=0 rng=SETS!B2
par=TS                      rdim=3 cdim=2 rng=DATA!A1
par=N                       rdim=0 cdim=0 rng=SETS!C2
$offecho

$Call gdxxrw "OptInput_BiH.xlsx" @gdxxrw.in
$GDXIN  OptInput_BiH.gdx
$LOAD z,s, d, b, c, TS, N
$GDXIN

ALIAS(d,dd);

SET
s_iter(s)
;

* Lower bound for the weights
w.LO(s,d)=0;


* Calculate the number of days within the season
d_s(s) = sum(d$(sum((c,t,z), TS(s,d,t,c,z))),1);

* Calculation of the bins values
Bins(c,b,s,z) = smin((d,t),TS(s,d,t,c,z)) + ((smax((d,t),TS(s,d,t,c,z)) - smin((d,t),TS(s,d,t,c,z)))/(CARD(b)+1))*ORD(b);

* Calculating L and A parameter according to the paper
L(c,b,s) = sum((d,t,z)$(TS(s,d,t,c,z)>Bins(c,b,s,z)),1)/(d_s(s)*CARD(t));
A(c,b,s,d) = sum((t,z)$(TS(s,d,t,c,z)>Bins(c,b,s,z)),1)/(CARD(t));

Equation

EQ_OBJ              
EQ_ErrorVarDef(c,b,s)   
EQ_ErrorDef(c,b,s)   
EQ_NumDays(s)        
EQ_WeightsDef(s,d)
EQ_WeightsLim(s)
;

EQ_OBJ.. objective =E= sum((c,b,s_iter), error(c,b,s_iter));

EQ_ErrorVarDef(c,b,s_iter).. error1(c,b,s_iter) + error2(c,b,s_iter) =E= error(c,b,s_iter);

EQ_ErrorDef(c,b,s_iter).. error1(c,b,s_iter) - error2(c,b,s_iter) =E= (L(c,b,s_iter) - sum(d, w(s_iter,d)/d_s(s_iter)*A(c,b,s_iter,d)));

EQ_NumDays(s_iter)..         sum(d, u(s_iter,d)) =E= N;

EQ_WeightsDef(s_iter,d).. w(s_iter,d) =L= u(s_iter,d)*d_s(s_iter);

EQ_WeightsLim(s_iter).. sum(d, w(s_iter,d)) =E= d_s(s_iter);


Model RepresentativeDays /all/ ;
RepresentativeDays.optfile=1;

* Lopping over the seasons and solving the model for each season separately. 
loop(s,
s_iter(s) = YES;
Solve RepresentativeDays using MIP minimizing objective;
s_iter(s) = NO;
);

execute_unload 'Results' Bins, TS, L, A, w.L, u.L;

$exit

* -----------------------------------------------------------------------
*                          POST PROCESSING
*`-----------------------------------------------------------------------
* (it might take 2-3 minutes to post process the data due to loopins)

SET
univ 'Set of hours within the years' /1*8760/
;
ALIAS(univ,univ2);



PARAMETERS
TYP_TS(s,d,t,c,z)               'Typical days selected by the program'
TYP_TS_WEIGHT(s,d,dd,t,z)     'Parameter with days replicated by the weight'

TS_HR(c,z,univ)                 'Original time series flattened to only one time variable'
TS_HR_2(c,z,univ)               'Auxillary copy of TS_HR'
TS_HR_ORD(c,z,univ)             'Original time series ordered by the highest to lowest'

TYP_TS_HR(c,z,univ)             'Typical weighted time series flattened to only one time variable'
TYP_TS_HR_2(c,z,univ)           'Auxillary copy of TYP_TS_HR'
TYP_TS_HR_ORD(c,z,univ)         'Typical weighted time series ordered by the highest to lowest'

order_org(c,z,univ)             'Parameter to order the original time series'
order_typ(c,z,univ)             'Parameter to order the typical time series'

SUMMARY_COMPARE(*,c,z,univ)     'Summarizing and comparing parameter'
;

SCALAR iter;
iter = 1;

* Flattening the original time series
loop((s,d,t)$(sum(c,TS(s,d,t,c,z))),
TS_HR(c,z,univ)$(ORD(univ)=iter) = TS(s,d,t,c,z);
iter = iter + 1;
);

TYP_TS(s,d,t,c,z)$(u.L(s,d)) = TS(s,d,t,c,z);

* Weighting the typical time series
TYP_TS_WEIGHT(s,d,dd,t,z)$(u.L(s,d) AND ORD(DD)<=round(w.L(s,d))) = TS(s,d,t,c,z);

* Flattening the typical weighted time series
iter = 1;
loop((s,d,dd,t)$(sum(c,TYP_TS_WEIGHT(s,d,dd,t,z))),
TYP_TS_HR(c,z,univ)$(ORD(univ)=iter) = TYP_TS_WEIGHT(s,d,dd,t,z);
iter = iter + 1;
);
  

* ORDERING THE ORIGINAL TIME SERIES
TS_HR_2(c,z,univ) = TS_HR(c,z,univ);
scalar pmin;
loop(c,
   loop(z,
   loop(univ2,
      pmin = -9999999.99;
      loop(univ$(TS_HR_2(c,z,univ)>pmin),
         order_org(c,z,univ2) = ord(univ);
         pmin = TS_HR_2(c,z,univ);
         );
         TS_HR_2(c,z,univ)$(order_org(c,z,univ2)=ord(univ)) =  -9999999.99;
         ); ); );

TS_HR_ORD(c,z,univ) =  sum(univ2$(order_org(c,z,univ)=ord(univ2)), TS_HR(c,z,univ2));

* ORDERING THE TYPICAL WEIGHTED TIME SERIES
TYP_TS_HR_2(c,z,univ) = TYP_TS_HR(c,z,univ);
scalar pmin;
loop(c,
   loop(z,
   loop(univ2,
      pmin = -9999999.99;
      loop(univ$(TYP_TS_HR_2(c,z,univ)>pmin),
         order_typ(c,z,univ2) = ord(univ);
         pmin = TYP_TS_HR_2(c,z,univ);
         );
         TYP_TS_HR_2(c,z,univ)$(order_typ(c,z,univ2)=ord(univ)) =  -9999999.99;
         ); ); );

TYP_TS_HR_ORD(c,z,univ) =  sum(univ2$(order_typ(c,z,univ)=ord(univ2)), TYP_TS_HR(c,z,univ2));

* Comparing parameter and export

SUMMARY_COMPARE('Original',c,z,univ) = TS_HR_ORD(c,z,univ);
SUMMARY_COMPARE('Typical',c,z,univ) = TYP_TS_HR_ORD(c,z,univ);

execute_unload 'Results' Bins, TS, L, A, w.L, u.L,TYP_TS,TYP_TS_WEIGHT, TS_HR, order_org, TS_HR_ORD, TYP_TS_HR_ORD, TYP_TS_HR, SUMMARY_COMPARE;
$exit