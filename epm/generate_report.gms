**********************************************************************
* ELECTRICITY PLANNING MODEL (EPM)
* Developed at the World Bank
**********************************************************************
* Description:
* This GAMS-based model is designed for electricity system planning, 
* incorporating capacity expansion, generation dispatch, and policy 
* constraints such as renewable energy targets, emissions reductions, 
* and market mechanisms.
*
* Author(s): ESMAP Modelling Team
* Organization: World Bank
* Version: 
* License: Creative Commons Zero v1.0 Universal
*
* Key Features:
* - Optimization of electricity generation and capacity planning
* - Inclusion of renewable energy integration and storage technologies
* - Multi-period, multi-region modeling framework
* - CO2 emissions constraints and policy instruments
*
* Notes:
* - Ensure GAMS is installed before running this model.
* - The model requires input data in .GDX or Excel format.
*
* Contact:
* Claire Nicolas, cnicolas@worldbank.org
**********************************************************************


$onMulti
* Report

set sumhdr /
  "Investment costs: $m",
  "Fixed O&M: $m",
  "Variable O&M: $m",
  "Startup costs: $m",
  "Fuel costs: $m",
  "Transmission costs: $m",
  "Spinning reserve costs: $m",
  "Unmet demand costs: $m",
  "Unmet country spinning reserve costs: $m",
  "Unmet country planning reserve costs: $m",
  "Unmet country CO2 backstop cost: $m",
  "Unmet system planning reserve costs: $m",
  "Unmet system spinning reserve costs: $m",
  "Unmet system CO2 backstop cost: $m",
  "Excess generation: $m",
  "VRE curtailment: $m",
  "Import costs with external zones: $m",
  "Export revenues with external zones: $m",
  "Import costs with internal zones: $m",
  "Export revenues with internal zones: $m",
  "Trade shared benefits: $m",
  "Carbon costs: $m",
  "CBAM levy: $m",
  "NPV of system cost: $m"
/;

* Set of demand-related summary labels
set dshdr /
  "Demand: GWh",
  "Electricity demand for H2 production: GWh",
  "Total Demand (Including P to H2): GWh",
  "Total production: GWh",
  "Unmet demand: GWh",
  "Surplus generation: GWh",
  "Imports exchange: GWh",
  "Exports exchange: GWh",
  "Net interchange: GWh",
  "Net interchange Ratio: GWh"
/;

* H2-specific
set dsH2hdr /
  "Electricity demand for H2 production: GWh",
  "Total H2 Production: mmBTU",
  "External Demand of H2: mmBTU",
  "Unmet External Demand of H2: mmBTU",
  "H2 produced for power production: mmBTU"
/;

set zgmap(z,g); option zgmap<gzmap;
set zH2map(z,hh); option zH2map<h2zmap;
set isExternal / Internal, External /;

set capexComponent /
  Generation,
  StorageEnergy,
  CSPThermalField,
  CSPStorage,
  Hydrogen,
  Transmission
/;

set capexComponentPlant(capexComponent) /
  Generation,
  StorageEnergy,
  CSPThermalField,
  CSPStorage
/;

set genCostCmp /
  "Investment costs: $m",
  "Fixed O&M: $m",
  "Variable Cost: $m"
/;

set fEnergyBalance /
  "UnmetDemand",
  "Surplus",
  "Imports",
  "Imports External",
  "Exports",
  "Exports External"
/;

Parameters

* ============================================================
* 1. CAPACITY
* ============================================================

  pCapacityPlant(z,g,y)                      'Installed capacity [MW] by plant, zone, and year'
  pNewCapacityPlant(z,g,y)                   'Newly added capacity [MW] by plant, zone, and year'
  pCapacityTechFuel(z,tech,f,y)              'Installed capacity [MW] by technology, fuel, and zone'
  pCapacityFuel(z,f,y)                       'Installed capacity [MW] by fuel and zone'
  pCapacityTechFuelCountry(c,tech,f,y)       'Installed capacity [MW] by technology, fuel, and country'
  pCapacityFuelCountry(c,f,y)                'Installed capacity [MW] by fuel and country'

  pRetirementsPlant(z,g,y)                   'Retired capacity [MW] by plant, zone, and year'
  pRetirementsFuel(z,f,y)                    'Retired capacity [MW] by fuel and zone'
  pRetirementsCountry(c,y)                   'Total retired capacity [MW] by country and year'
  pRetirementsFuelCountry(c,f,y)             'Retired capacity [MW] by fuel and country'
  
  pNewCapacityFuel(z,f,y)                    'Newly added capacity [MW] by fuel and zone'
  pNewCapacityTech(z,tech,y)                 'Newly added capacity [MW] by technology and zone'
  pNewCapacityTechFuel(z,tech,f,y)           'Newly added capacity [MW] by technology, fuel, and zone'
  pNewCapacityFuelCountry(c,f,y)             'Newly added capacity [MW] by fuel and country'
  pNewCapacityTechCountry(c,tech,y)          'Newly added capacity [MW] by technology and country'
  pNewCapacityTechFuelCountry(c,tech,f,y)    'Newly added capacity [MW] by technology, fuel, and country'
  
  pAdditionalTransmissionCapacity(z, z2, y)
  pTransmissionCapacity(z,z2,y)        'Total available transmission capacity [MW] between internal zones'
  pNewTransmissionCapacity(z,z2,y)           'New transmission capacity built [MW] between internal zones'
  pAdditionalTransmissionCapacityExt(z,zext,y) 'Cumulative new interconnector capacity [MW] from zone z to external zone zext'
  pNewTransmissionCapacityExt(z,zext,y)      'New interconnector capacity built [MW] from zone z to external zone zext'

  pCapacitySummary(z,*,y)                    'Summary of capacity indicators [MW] by zone and year'
  pCapacitySummaryCountry(c,*,y)             'Summary of capacity indicators [MW] by country and year'
  
  pCapacityPlantH2(z,hh,y)                   'Capacity plan of electrolyzers [MW] by zone'
  pGeneratorTechFuel(g,tech,f)               'Mapping of generator to technology and fuel'
  pZoneCountry(z,c)                          'Mapping of zone to country'

* ============================================================
* 2. COSTS
* ============================================================

  pCostsPlant(z, g, *, y)                       'Yearly cost breakdown by plant and year'
  
  pCapexInvestmentPlant(z, g, *, y) 'CAPEX investment [USD] by plant and component'
  pCapexInvestmentTransmission(z, z2, y) 'Transmission CAPEX [USD] by line and year'
  pCapexInvestmentTransmissionExt(z, zext, y) 'Interconnector CAPEX [USD] to external zones by line and year'
  pCapexInvestmentComponent(z, *, y) 'Annual CAPEX investment [USD] by component and zone'                                          
  pCapexInvestment(z, y)                        'Annual CAPEX investment in USD by zone and year'

  pHourlyPrice(z, q, d, t, y)                   'Marginal cost [USD/MWh] by zone, time, and year'
  pImportCostsInternal(z, y)                    'Import costs with internal zones [USD] by zone and year, net of the CBAM levy'
  pExportRevenuesInternal(z, y)                 'Export revenues with internal zones [USD] by zone and year'
  pCBAMLevyPaid(z, z2, y)                       'CBAM levy [USD] paid on the flow z→z2 (energy received in z2) by year'
  pCongestionRevenues(z, z2, y)                 'Congestion rents [USD] from saturated lines z→z2 by year, net of the CBAM levy'
  pTradeSharedBenefits(z, y)                    'Congestion rents shared equally between countries [USD] by zone and year'

  pCosts(z, *, y)                               'Annual cost summary [million USD] by zone and year'
  pDiscountedWeightedCosts(z, *, y)             'Discounted weighted annual cost [million USD] by zone and year'
  pNetPresentCost(z, *)                         'Total cost [million USD] by zone and cost category'
  pCostsCountry(c, *, y)                        'Annual cost summary [million USD] by country and year'
  pCostsSystem(sumhdr, y)                       'Annual cost summary [million USD] by system and year'
  pNetPresentCostSystem(*)                      'System-level cost summary [million USD], weighted and discounted'
  pNetPresentCostSystemPerMWh(*)                'System-level cost summary [$ / MWh], weighted and discounted'
  pYearlySystemCostEnergyBasis(y)                'System cost energy denominator [MWh] by year'
  pDiscountedDemandZoneMWh(z)                    'Discounted electricity demand basis [MWh] by zone'
  pDiscountedDemandCountryMWh(c)                 'Discounted electricity demand basis [MWh] by country'
  pDiscountedDemandSystemMWh                     'Discounted electricity demand basis [MWh] for the system'

  pFuelCosts(z, f, y)                           'Annual fuel costs [million USD] by fuel, zone, and year'
  pFuelCostsCountry(c, f, y)                    'Annual fuel costs [million USD] by fuel, country, and year'
  pFuelConsumption(z, f, y)                     'Annual fuel consumption [MMBtu] by fuel, zone, and year'
  pFuelConsumptionCountry(c, f, y)              'Annual fuel consumption [MMBtu] by fuel, country, and year'

* ============================================================
* 3. ENERGY BALANCE
* ============================================================

  pEnergyPlant(z,g,y)                     'Annual energy generation by plant [GWh]'
  pEnergyFuel(z,f,y)                      'Annual energy generation by fuel and zone [GWh]'
  pEnergyFuelCountry(c,f,y)               'Annual energy generation by fuel and country [GWh]'
  pEnergyFuelComplete(z,*,y)              'Energy balance by fuel and slack components [GWh]'
  pEnergyTechFuel(z,tech,f,y)             'Annual energy generation by technology, fuel, and zone [GWh]'
  pEnergyTechFuelComplete(z,*,*,y)        'Energy balance by technology, fuel, and slack components [GWh]'
  pEnergyTechFuelCountry(c,tech,f,y)      'Annual energy generation by technology, fuel, and country [GWh]'
  
  pEnergyBalance(z,*,y)                   'Annual supply-demand balance by zone [GWh]'
  pEnergyBalanceCountry(c,*,y)            'Annual supply-demand balance by country [GWh]'
  pEnergyBalanceH2(z,*,y)                 'Annual hydrogen supply-demand balance by zone [mmBTU]'
  pEnergyBalanceCountryH2(c,*,y)          'Annual hydrogen supply-demand balance by country [mmBTU]'
  
  pUtilizationPlant(z,g,y)                'Annual plant utilization factor'
  pUtilizationTech(z,tech,y)              'Annual technology utilization factor'
  pUtilizationFuel(z,f,y)                 'Annual average capacity factor by fuel'
  pUtilizationTechFuel(z,tech,f,y)        'Annual average capacity factor by technology and fuel'
  pUtilizationFuelCountry(c,f,y)          'Annual average capacity factor by fuel and country'
  pUtilizationTechFuelCountry(c,tech,f,y) 'Annual average capacity factor by technology, fuel, and country'

* ============================================================
* 4. ENERGY DISPATCH
* ============================================================

  pDispatchPlant(z, y, q, d, g, t, *)      'Plant-level hourly dispatch and reserve [MW]'
  pDispatchFuel(z, y, q, d, f, t)          'Fuel-level hourly dispatch [MW]'
  pDispatchTechFuel(z, y, q, d, tech, f, t) 'Technology-fuel level hourly dispatch [MW]'
  pDispatch(z, y, q, d, *, t)              'Zone-level hourly dispatch and flows [MW]'

* ============================================================
* 5. RESERVES
* ============================================================

  pReserveSpinningPlantZone(z,g,y)        'Spinning reserve provided by plant [MWh] per zone and year'
  pReserveSpinningFuelZone(z,f,y)         'Spinning reserve provided by fuel [MWh] per zone and year'
  pReserveSpinningTechFuelZone(z,tech,f,y) 'Spinning reserve provided by technology-fuel [GWh] per zone and year'
  pReserveSpinningPlantCountry(c,g,y)     'Spinning reserve provided by plant [MWh] per country and year'
  pReserveSpinningTechFuelCountry(c,tech,f,y) 'Spinning reserve provided by technology-fuel [GWh] per country and year'
  
  pReserveMargin(z,*,y)                   'Reserve margin indicators by zone and year'
  pReserveMarginCountry(c,*,y)            'Reserve margin indicators by country and year'

* ============================================================
* 6. INTERCONNECTIONS
* ============================================================

  pInterchange(z, z2, y)                'Annual energy exchanged [GWh] between internal zones'
  pInterconUtilization(z, z2, y)        'Interconnection utilization [%] between internal zones'
  pLossesTransmission(z, y)             'Transmission losses [MWh] per internal zone'
  pInterchangeCountry(c, c2, y)         'Annual energy exchanged [GWh] between countries'
  pLossesTransmissionCountry(c, y)      'Transmission losses [MWh] per country'
  isCongested(z, z2, q, d, t, y)        'Congestion indicator for line z-z2 at time q,d,t,y'
  pCongestionShare(z, z2, y)            'Share of time congested [%] for line z-z2'

  pHourlyInterchangeExternal(z, y, q, d, *, t)            'Hourly external trade [MW] per zone'
  pYearlyInterchangeExternal(z, *, y)                     'Annual external trade [GWh] per zone'
  pYearlyInterchangeExternalCountry(c, *, y)              'Annual external trade [GWh] per country'
  pHourlyInterchangeExternalCountry(c, y, q, d, *, t)     'Hourly external trade [MW] per country'
  pHourlyFlow(z, z2, y, q, d, t)                          'Hourly flow [MW] on each internal line, from z to z2'
  pHourlyFlowExternal(z, zext, y, q, d, *, t)             'Hourly flow [MW] at each external interconnection, Imports or Exports'

  pInterchangeExternalExports(z, zext, y)                 'Annual exports [GWh] from zone z to external zone zext'
  pInterchangeExternalImports(zext, z, y)                 'Annual imports [GWh] from external zone zext to zone z'
  pInterconUtilizationExternalExports(z, zext, y)         'External export line utilization [%] zone z to zext'
  pInterconUtilizationExternalImports(zext, z, y)         'External import line utilization [%] zext to zone z'
  pNetImport(z, *, y, isExternal)                    'Net import [GWh] from zAll to z by year (positive = import, negative = export)'

* ============================================================
* 7. EMISSIONS
* ============================================================
                                         
  pEmissionsZone(z,y)                    'CO2 emissions [Mt] by zone and year'
  pEmissionsIntensityZone(z,y)           'CO2 intensity [tCO2/GWh] by zone and year'
  pEmissionsCountrySummary(c,*,y)        'CO2 emissions [Mt] by country, type, and year'
  pEmissionsIntensityCountry(c,y)        'CO2 intensity [tCO2/GWh] by country and year'
  
  pEmissionMarginalCostsCountry(c,y)     'Marginal cost of country emission constraint [USD/tCO2]'
  pEmissionMarginalCosts(y)              'Marginal cost of system emission constraint [USD/tCO2]'

* ============================================================
* 8. PRICES
* ============================================================
   
  pPrice(z,y)                              'Demand-weighted average electricity price [USD/MWh] by zone and year'
  pPriceExport(z,y)                        'Flow-weighted average export price [USD/MWh] by zone and year'
  pPriceImport(z,y)                        'Flow-weighted average import price [USD/MWh] by zone and year'
  pPriceHub(z,y)                           'Flow-weighted hub price [USD/MWh] by zone and year'
  pPriceCountry(c,y)                       'Demand-weighted average electricity price [USD/MWh] by country and year'
  pPriceExportCountry(c,y)                 'Flow-weighted average export price [USD/MWh] by country and year'
  pPriceImportCountry(c,y)                 'Flow-weighted average import price [USD/MWh] by country and year'

* ============================================================
* 9. SPECIAL TECHNOLOGIES
* ============================================================

  pCSPBalance(y,g,q,d,*,t)                  'CSP hourly output by type [MW]'
  pCSPComponents(g,*,y)                     'CSP installed components and metrics'
  pPVwSTOBalance(y,q,d,g,*,t)               'PV+Storage hourly output by type [MW]'
  pPVwSTOComponents(g,*,y)                  'PV+Storage installed components and metrics'
  pStorageBalance(y,g,q,d,*,t)              'Generic storage hourly output by type [MW]'
  pStorageComponents(g,*,y)                 'Generic storage installed components and metrics'
  pSolarValueZone(z,y)                      'Average market value of solar [USD/MWh]'
  pSolarCost(z,y)                           'Levelized cost of solar [USD/MWh]'
  pSolarPower(z,q,d,t,y)                    'Solar hourly output [MWh]'

* ============================================================
* 10. METRICS
* ============================================================

  pPlantAnnualLCOE(z,g,y)          'Plant-level LCOE [USD/MWh] by year'
  pGenCostsPerMWh(z,genCostCmp,y)   'Zone generation cost by component [USD/MWh]'
  pNetPresentCostPerMWh(z,sumhdr)  'Zone cost per discounted demand [USD/MWh]'
  pNetPresentCostCountryPerMWh(c,sumhdr) 'Country cost per discounted demand [USD/MWh]'
  pCostsPerMWh(z,sumhdr,y)         'Zone average cost by component [USD/MWh]'
  pCostsCountryPerMWh(c,sumhdr,y)  'Country average cost by component [USD/MWh]'
  pCostsSystemPerMWh(sumhdr, y)    'System average cost [USD/MWh] by year'

* ============================================================
* 11. modeltype PARAMETERS
* ============================================================
   pSolverParameters(*)                      'modeltype parameters'                                                                                 
;

* Mapping

pGeneratorTechFuel(g, tech, f) = sum(z, gmap(g, z, tech, f));
pGeneratorTechFuel(g, tech, f)$pGeneratorTechFuel(g, tech, f) = 1;

pZoneCountry(z, c) = zcmap(z, c);
pZoneCountry(z, c)$pZoneCountry(z, c) = 1;


* ============================================================
* 1. CAPACITY
* ============================================================

* ---------------------------------------------------------
* Plant and technology-level capacity and utilization
* ---------------------------------------------------------
* Records installed capacity, retirements, and utilization
* factors for each plant and aggregated by technology:
*   - pCapacityPlant: installed capacity by plant
*   - pRetirementsPlant: retired capacity by plant

* ---------------------------------------------------------

pCapacityPlant(zgmap(z,g),y)                 = vCap.l(g,y);

pNewCapacityPlant(zgmap(z,g),y)              = vBuild.l(g,y);

pRetirementsPlant(zgmap(z,g),y)                  = vRetire.l(g,y);


* ---------------------------------------------------------
* Capacity, new builds, retirements, and utilization by fuel and technology
* ---------------------------------------------------------
* Tracks installed capacity, new capacity, and retirements
* disaggregated by fuel type and technology. 
* Also computes utilization factors:
*   - pCapacityTechFuel / pCapacityFuel: installed capacity
*   - pNewCapacityFuel / pNewCapacityTech: new builds
*   - pRetirementsFuel: retirements

* ---------------------------------------------------------

* Installed capacity by technology and fuel [MW]
pCapacityTechFuel(z, tech, f, y) =
  sum((gzmap(g, z), gtechmap(g, tech), gprimf(g, f)), vCap.l(g, y));

* Installed capacity by fuel [MW]
pCapacityFuel(z, f, y) =
  sum((gzmap(g, z), gprimf(g, f)), vCap.l(g, y));

* New capacity by fuel [MW]
pNewCapacityFuel(z, f, y) =
  sum((gzmap(g, z), gprimf(g, f)), vBuild.l(g, y));

* New capacity by technology [MW]
pNewCapacityTech(z, tech, y) =
  sum((gzmap(g, z), gtechmap(g, tech), gprimf(g, f)), vBuild.l(g, y));

* New capacity by technology and fuel [MW]
pNewCapacityTechFuel(z, tech, f, y) =
  sum((gzmap(g, z), gtechmap(g, tech), gprimf(g, f)), vBuild.l(g, y));

* Retirements by fuel [MW]
pRetirementsFuel(z, f, y) =
  sum((gzmap(g, z), gprimf(g, f)), vRetire.l(g, y));

* ---------------------------------------------------------
* Transmission capacity expansion and annual limits
* ---------------------------------------------------------
* pNewTransmissionCapacity:
*   - Incremental transmission capacity built in year y
*   - Based on yearly build decisions and per-line capacity
*
* pTransmissionCapacity:
*   - Total available transfer capacity in a year
*   - Equals existing maximum transfer limit plus any new additions
* ---------------------------------------------------------

pNewTransmissionCapacity(sTopology(z,z2),y) =
  vBuildTransmissionLine.l(z,z2,y)
  * symmax(pNewTransmission,z,z2,"CapacityPerLine")
  * fAllowTransferExpansion;

* Interconnectors to external zones (pNewTransmissionExt)
pNewTransmissionCapacityExt(sTopologyExt(z,zext),y) =
  vBuildTransmissionLineExt.l(z,zext,y)
  * pNewTransmissionExt(z,zext,"CapacityPerLine")
  * fAllowTransferExpansion;

pAdditionalTransmissionCapacityExt(sTopologyExt(z,zext),y) =
  vNewTransmissionLineExt.l(z,zext,y)
  * pNewTransmissionExt(z,zext,"CapacityPerLine")
  * fAllowTransferExpansion;

pAdditionalTransmissionCapacity(sTopology(z,z2),y) = vNewTransmissionLine.l(z,z2,y)*symmax(pNewTransmission,z,z2,"CapacityPerLine")*fAllowTransferExpansion;                                                                                                        
pTransmissionCapacity(sTopology(z,z2),y) = pAdditionalTransmissionCapacity(z,z2,y) + smax(q, pTransferLimit(z,z2,q,y)) ; 

* ---------------------------------------------------------
* Country-level capacity, new builds, retirements, and utilization
* ---------------------------------------------------------
* Aggregates zonal results to the country level:
*   - pCapacityPlantCountry: installed capacity by plant
*   - pCapacityTechFuelCountry / pCapacityFuelCountry: installed capacity by tech-fuel or fuel
*   - pNewCapacityFuelCountry / pNewCapacityTechCountry: new builds by fuel or tech
*   - pRetirementsFuelCountry / pRetirementsCountry: retirements by fuel and total
*   - pUtilizationFuelCountry / pUtilizationTechFuelCountry:
*       utilization factors (energy ÷ capacity × hours) by fuel or tech-fuel
* ---------------------------------------------------------

pCapacityTechFuelCountry(c, tech, f, y) =
  sum(zcmap(z, c), pCapacityTechFuel(z, tech, f, y));

pCapacityFuelCountry(c, f, y) =
  sum(zcmap(z, c), pCapacityFuel(z, f, y));

pNewCapacityFuelCountry(c, f, y) =
  sum(zcmap(z, c), pNewCapacityFuel(z, f, y));

pNewCapacityTechCountry(c, tech, y) =
  sum(zcmap(z, c), pNewCapacityTech(z, tech, y));

pNewCapacityTechFuelCountry(c, tech, f, y) =
  sum(zcmap(z, c), pNewCapacityTechFuel(z, tech, f, y));

pRetirementsFuelCountry(c, f, y) =
  sum(zcmap(z, c), pRetirementsFuel(z, f, y));

pRetirementsCountry(c, y) =
  sum((zcmap(z, c), f), pRetirementsFuel(z, f, y));

* ---------------------------------------------------------
* Capacity summary at zone and country level [MW]
* ---------------------------------------------------------
* Provides aggregated indicators of system capacity:
*   - Available capacity
*   - Peak demand (with and without power-to-hydrogen load)
*   - New capacity builds
*   - Retired capacity
*   - Committed total transmission capacity
* Reported at both zonal and country aggregation levels.
* ---------------------------------------------------------

pCapacitySummary(z,"Available capacity: MW",y) = sum(gzmap(g,z), vCap.l(g,y));
pCapacitySummary(z,"Peak demand: MW"       ,y) = smax((q,d,t), pDemandData(z,q,d,y,t)*pEnergyEfficiencyFactor(z,y));
pCapacitySummary(z,"Peak demand including P to H2: MW"       ,y) = smax((h2zmap(hh,z),q,d,t), pDemandData(z,q,d,y,t)*pEnergyEfficiencyFactor(z,y) + vH2PwrIn.l(hh,q,d,t,y))$fEnableH2Production+1e-6;
pCapacitySummary(z,"New capacity: MW"      ,y) = sum(gzmap(g,z), vBuild.l(g,y));
pCapacitySummary(z,"Retired capacity: MW"  ,y) = sum(gzmap(g,z), vRetire.l(g,y));
pCapacitySummary(z,"Committed Total TX capacity: MW"  ,y) = sum((z2,q), pTransferLimit(z,z2,q,y)/card(q));

pCapacitySummaryCountry(c,"Available capacity: MW",y) = sum(zcmap(z,c), pCapacitySummary(z,"Available capacity: MW",y));
pCapacitySummaryCountry(c,"Peak demand: MW"       ,y) = smax((q,d,t), sum(zcmap(z,c), pDemandData(z,q,d,y,t)*pEnergyEfficiencyFactor(z,y)));
pCapacitySummaryCountry(c,"New capacity: MW"      ,y) = sum(zcmap(z,c), pCapacitySummary(z,"New capacity: MW",y));
pCapacitySummaryCountry(c,"Retired capacity: MW"  ,y) = sum(zcmap(z,c), pCapacitySummary(z,"Retired capacity: MW",y));
pCapacitySummaryCountry(c,"Committed Total TX capacity: MW",y) = sum(zcmap(z,c), pCapacitySummary(z,"Committed Total TX capacity: MW",y));

* H2 model additions
pCapacityPlantH2(zh2map(z,hh),y) = vCapH2.l(hh,y)$fEnableH2Production+1e-6;

* ============================================================
* 2. COSTS
* ============================================================

* Reporting costs by plant
* Plant-level cost reporting (prettier formatting)
pCostsPlant(z, g, "Investment costs: $m", y)$gzmap(g, z) =
  vAnnGenCapex.l(g, y) / 1e6;

pCostsPlant(z, g, "Fixed O&M: $m", y)$gzmap(g, z) =
  (
    vCap.l(g, y)      * pGenData(g, "FOMperMW")
    + vCapStor.l(g, y)  * pStorageData(g, "FixedOMMWh")
    + vCapStor.l(g, y)  * pCSPData(g, "Storage", "FixedOMMWh")
    + vCapTherm.l(g, y) * pCSPData(g, "Thermal field", "FixedOMMWh")
  ) / 1e6;

pCostsPlant(z, g, "Variable Cost: $m", y)$gzmap(g, z) =
  sum((gfmap(g, f), q, d, t),
    pVarCost(g, f, y) * vPwrOut.l(g, f, q, d, t, y) * pHours(q, d, t)
  ) / 1e6;

pCostsPlant(z, g, "Spinning Reserve Cost: $m", y)$gzmap(g, z) =
  sum((q, d, t),
    vSpinningReserve.l(g, q, d, t, y) * pGenData(g, "ReserveCost") * pHours(q, d, t)
  ) / 1e6;

* ---------------------------------------------------------
* Plant-level CAPEX investment breakdown [USD]
* ---------------------------------------------------------
* Stores the non-Investment costs flows for each plant and
* component so that we can add dedicated transmission and
* hydrogen entries later on.
* ---------------------------------------------------------

* Generation CAPEX - with capex trajectories (dc)
pCapexInvestmentPlant(zgmap(z,g), "Generation", y)$((not st(g)) and dc(g)) =
  1e6 * vBuild.l(g, y) * pGenData(g, "Capex") * pCapexTrajectories(g, y);

* Generation CAPEX - without capex trajectories (ndc) - use trajectory = 1
pCapexInvestmentPlant(zgmap(z,g), "Generation", y)$((not st(g)) and ndc(g)) =
  1e6 * vBuild.l(g, y) * pGenData(g, "Capex");

* Storage CAPEX - with capex trajectories (dc)
pCapexInvestmentPlant(zgmap(z,g), "StorageEnergy", y)$((st(g)) and (not cs(g)) and dc(g)) =
  1e3 * vBuildStor.l(g, y) * pStorageData(g, "CapexMWh") * pCapexTrajectories(g, y) +
  1e6 * vBuild.l(g, y) * pGenData(g, "Capex") * pCapexTrajectories(g, y);

* Storage CAPEX - without capex trajectories (ndc) - use trajectory = 1
pCapexInvestmentPlant(zgmap(z,g), "StorageEnergy", y)$((st(g)) and (not cs(g)) and ndc(g)) =
  1e3 * vBuildStor.l(g, y) * pStorageData(g, "CapexMWh") +
  1e6 * vBuild.l(g, y) * pGenData(g, "Capex");

* CSP Thermal Field CAPEX - with capex trajectories (dc)
pCapexInvestmentPlant(zgmap(z,g), "CSPThermalField", y)$(cs(g) and dc(g)) =
  1e3 * vBuildTherm.l(g, y) * pCSPData(g, "Thermal Field", "CapexMWh") * 1e3 * pCapexTrajectories(g, y);

* CSP Thermal Field CAPEX - without capex trajectories (ndc) - use trajectory = 1
pCapexInvestmentPlant(zgmap(z,g), "CSPThermalField", y)$(cs(g) and ndc(g)) =
  1e3 * vBuildTherm.l(g, y) * pCSPData(g, "Thermal Field", "CapexMWh") * 1e3;

* CSP Storage CAPEX - with capex trajectories (dc)
pCapexInvestmentPlant(zgmap(z,g), "CSPStorage", y)$(cs(g) and dc(g)) =
  1e3 * vBuildStor.l(g, y) * pCSPData(g, "Storage", "CapexMWh") * pCapexTrajectories(g, y);

* CSP Storage CAPEX - without capex trajectories (ndc) - use trajectory = 1
pCapexInvestmentPlant(zgmap(z,g), "CSPStorage", y)$(cs(g) and ndc(g)) =
  1e3 * vBuildStor.l(g, y) * pCSPData(g, "Storage", "CapexMWh");

* Derive zonal totals per component (generation-related ones come from plants)
pCapexInvestmentComponent(z, capexComponentPlant, y) =
  sum(zgmap(z, g), pCapexInvestmentPlant(z, g, capexComponentPlant, y));

* Hydrogen CAPEX is tracked separately
pCapexInvestmentComponent(z, "Hydrogen", y)$fEnableH2Production =
  1e6 * sum(zH2map(z, hh),
    vBuildH2.l(hh, y) * pH2Data(hh, "Capex") * pCapexTrajectoriesH2(hh, y)
  );

* Transmission CAPEX additions: half of each internal line on each end zone, full cost of external interconnectors on zone z
pCapexInvestmentComponent(z, "Transmission", y)$(fAllowTransferExpansion and (sum(sTopology(z, z2), 1) + sum(sTopologyExt(z, zext), 1))) =
  0.5 * sum(sTopology(z, z2),
    vBuildTransmissionLine.l(z, z2, y)
    * symmax(pNewTransmission, z, z2, "CostPerLine")
    * 1e6
  )
  + sum(sTopologyExt(z, zext),
    vBuildTransmissionLineExt.l(z, zext, y)
    * pNewTransmissionExt(z, zext, "CostPerLine")
    * 1e6
  );

pCapexInvestmentTransmission(sTopology(z, z2), y)$fAllowTransferExpansion =
  0.5 * vBuildTransmissionLine.l(z, z2, y)
  * symmax(pNewTransmission, z, z2, "CostPerLine")
  * 1e6;

pCapexInvestmentTransmissionExt(sTopologyExt(z, zext), y)$fAllowTransferExpansion =
  vBuildTransmissionLineExt.l(z, zext, y)
  * pNewTransmissionExt(z, zext, "CostPerLine")
  * 1e6;

* ---------------------------------------------------------
* Zone-level CAPEX investment flows [$]
* ---------------------------------------------------------
* Captures the annual capital expenditures for new builds
* in zone z and year y, before annualization.
*
* Components:
*   - Generation builds (MW × $/MW × cost trajectory)
*   - Storage builds (MWh × $/MWh × cost trajectory)
*   - CSP thermal field and storage builds (MWh × $/MWh × trajectory)
*   - Hydrogen builds (MW × $/MW × cost trajectory), optional
*   - Small epsilon added to avoid divide-by-zero issues
* ---------------------------------------------------------

pCapexInvestment(z, y) =
  sum(capexComponent, pCapexInvestmentComponent(z, capexComponent, y))
  + 1e-6;


* ---------------------------------------------------------
* Price calculation [$/MWh]
* ---------------------------------------------------------
* Market clearing price derived from the dual variable of the
* demand-supply balance constraint, scaled by operating hours,
* discount rate (pRR), and year weight.
* --------------------------------------------------------

pHourlyPrice(z,q,d,t,y)$(pHours(q,d,t)) = -eDemSupply.m(z,q,d,t,y)/pHours(q,d,t)/pRR(y)/pWeightYear(y);

* ---------------------------------------------------------
* Import and export costs with internal zones [$]
* ---------------------------------------------------------
* Import costs:
*   - Value of inflows from neighboring zones
*   - Calculated as local price × imported flow × hours
*
* Export revenues:
*   - Value of outflows to neighboring zones
*   - Negative sign ensures revenues reduce total cost
*
* The trade terms of this section sum over every connected zone
* (alias z2), not over Zd. Zd only holds the zones with demand, so a
* link to a zone without demand (a transit hub) would be booked on
* the hub side alone, and internal trade would stop netting to zero
* across the region.
* ---------------------------------------------------------

* CBAM levy paid on each internal flow (zero unless pCBAMLevy is supplied), on the energy
* received in z2, as in eYearlyCBAMCost. The importer's price already contains the levy, so
* the import cost below and the congestion rent are taken net of it, and the levy itself is
* reported once, in "CBAM levy: $m". Internal trade still nets to zero across the region.
pCBAMLevyPaid(sTopology(z,z2),y) = sum((q,d,t), pCBAMLevy(z,z2,y)*vFlow.l(z,z2,q,d,t,y)*(1 - pLossFactorInternal(z2,z,y))*pHours(q,d,t));

pImportCostsInternal(z,y) = sum((sTopology(z2,z),q,d,t), pHourlyPrice(z,q,d,t,y)*vFlow.l(z2,z,q,d,t,y)*pHours(q,d,t))
                          - sum(sTopology(z2,z), pCBAMLevyPaid(z2,z,y));

pExportRevenuesInternal(z,y) = - sum((sTopology(z,z2),q,d,t), pHourlyPrice(z,q,d,t,y)*vFlow.l(z,z2,q,d,t,y)*pHours(q,d,t));

* ---------------------------------------------------------
* Congestion rents between zones [$]
* ---------------------------------------------------------
* Difference in marginal prices × traded flow × hours
* Negative sign ensures consistency with rent allocation
* ---------------------------------------------------------

pCongestionRevenues(sTopology(z,z2),y) = - sum((q,d,t), (pHourlyPrice(z2,q,d,t,y) - pHourlyPrice(z,q,d,t,y))*vFlow.l(z,z2,q,d,t,y)*pHours(q,d,t))
                                         + pCBAMLevyPaid(z,z2,y);

* ---------------------------------------------------------
* Trade shared benefits [$]
* ---------------------------------------------------------
* Congestion rents are split equally (50/50) between
* importing and exporting zones as the allocation rule
* ---------------------------------------------------------

pTradeSharedBenefits(z,y) = 0.5*sum(sTopology(z2,z), pCongestionRevenues(z2,z,y)) + 0.5*sum(sTopology(z,z2), pCongestionRevenues(z,z2,y));

* ---------------------------------------------------------
* Net trade costs with internal zones [$]
* ---------------------------------------------------------
* Equivalent formulation where:
*   Trade cost = Import cost + Export revenues + Shared rents
* This matches pricing trades at the average marginal price
* between connected zones
* ---------------------------------------------------------

* pTradeCostsInternal(z,y) = pExportRevenuesInternal(z,y) + pImportCostsInternal(z,y) + pTradeSharedBenefits(z,y);

* ---------------------------------------------------------
* Demand allocation [GWh → TWh]
* ---------------------------------------------------------
* Zone-level demand:
*   - Sum of hourly demand × operating hours
*   - Adjusted by efficiency factor
*   - Converted from GWh to TWh
*
* Country-level demand:
*   - Aggregation of zonal demand by mapping zones to countries
* ---------------------------------------------------------
Parameter
  pDemandEnergyZone(z,y)         'Total energy demand [GWh] by zone and year'
  pDemandEnergyCountry(c,y)      'Total energy demand [GWh] by country and year'
  pDemandEnergySystem(y)         'Total system energy demand [GWh] by year'
  pDemandPeakZone(z,y)           'Peak demand [MW] by zone and year'
  pDemandPeakCountry(c,y)        'Peak demand [MW] by country and year'
  pDemandPeakSystem(y)           'Peak demand [MW] by year'
;

pDemandEnergyZone(z,y) = sum((q,d,t), pDemandData(z,q,d,y,t) * pHours(q,d,t) * pEnergyEfficiencyFactor(z,y)) / 1e3;
pDemandEnergyCountry(c,y) = sum(zcmap(z,c), pDemandEnergyZone(z,y));
pDemandEnergySystem(y) = sum(z, pDemandEnergyZone(z,y));

pDemandPeakZone(z,y) = smax((q,d,t), pDemandData(z,q,d,y,t) * pEnergyEfficiencyFactor(z,y));
pDemandPeakCountry(c,y) = smax((q,d,t), sum(zcmap(z,c), pDemandData(z,q,d,y,t) * pEnergyEfficiencyFactor(z,y)));
pDemandPeakSystem(y) = smax((q,d,t), sum(z, pDemandData(z,q,d,y,t) * pEnergyEfficiencyFactor(z,y)));

* ---------------------------------------------------------
* Zone-level cost components [$m]
* ---------------------------------------------------------
* Each entry in pCosts stores one annual cost component
* at the zonal level in million $.
*
* Categories included:
*   - Investment costs
*   - Fixed O&M
*   - Variable O&M
*   - Fuel costs
*   - Transmission costs
*   - Spinning reserve costs
*   - Unmet demand, reserve, and CO2 backstop costs
*       (allocated proportionally to zonal demand at country/system level)
*   - Excess generation
*   - VRE curtailment
*   - Import/export costs (external and internal zones)
*   - Trade shared benefits
*   - Carbon costs (system-wide total)
* ---------------------------------------------------------

* Investment-related costs
pCosts(z, "Investment costs: $m", y) =
  vAnnCapex.l(z, y) / 1e6;

pCosts(z, "Transmission costs: $m", y) =
  vAnnualizedTransmissionCapex.l(z, y) / 1e6;

* Operation-related costs
pCosts(z, "Fixed O&M: $m", y) =
  vYearlyFOMCost.l(z, y) / 1e6;

pCosts(z, "Variable O&M: $m", y) =
  vYearlyVOMCost.l(z, y) / 1e6;

pCosts(z, "Startup costs: $m", y) =
  vYearlyStartupCost.l(z, y) / 1e6;

pCosts(z, "Fuel costs: $m", y) =
  vYearlyFuelCost.l(z, y) / 1e6;

* System balancing costs
pCosts(z, "Unmet demand costs: $m", y) =
  vYearlyUSECost.l(z, y) / 1e6;

pCosts(z, "Excess generation: $m", y) =
  vYearlySurplus.l(z, y) / 1e6;

pCosts(z, "VRE curtailment: $m", y) =
  vYearlyCurtailmentCost.l(z, y) / 1e6;

* Reserve-related costs
pCosts(z, "Spinning reserve costs: $m", y) =
  vYearlySpinningReserveCost.l(z, y) / 1e6;

pCosts(z, "Unmet country spinning reserve costs: $m", y) =
  sum(c$(zcmap(z, c) and pDemandEnergyCountry(c, y) > 0),
    vYearlyUnmetSpinningReserveCostCountry.l(c, y) * (pDemandEnergyZone(z, y) / pDemandEnergyCountry(c, y))
  ) / 1e6;

pCosts(z, "Unmet country planning reserve costs: $m", y) =
  sum(c$(zcmap(z, c) and pDemandEnergyCountry(c, y) > 0),
    vYearlyUnmetPlanningReserveCostCountry.l(c, y) * (pDemandEnergyZone(z, y) / pDemandEnergyCountry(c, y))
  ) / 1e6;

pCosts(z, "Unmet system planning reserve costs: $m", y) =
  vYearlyUnmetPlanningReserveCostSystem.l(y) * (pDemandEnergyZone(z, y) / pDemandEnergySystem(y)) / 1e6;

pCosts(z, "Unmet system spinning reserve costs: $m", y) =
  vYearlyUnmetSpinningReserveCostSystem.l(y) * (pDemandEnergyZone(z, y) / pDemandEnergySystem(y)) / 1e6;

* Carbon-related costs
pCosts(z, "Carbon costs: $m", y) =
  vYearlyCarbonCost.l(z, y) / 1e6;

pCosts(z, "Unmet country CO2 backstop cost: $m", y) =
  sum(c$(zcmap(z, c) and pDemandEnergyCountry(c, y) > 0),
    vYearlyCO2BackstopCostCountry.l(c, y) * (pDemandEnergyZone(z, y) / pDemandEnergyCountry(c, y))
  ) / 1e6;

pCosts(z, "Unmet system CO2 backstop cost: $m", y) =
  vYearlyCO2BackstopCostSystem.l(y) * (pDemandEnergyZone(z, y) / pDemandEnergySystem(y)) / 1e6;

* Trade-related costs
pCosts(z, "Import costs with internal zones: $m", y) =
  pImportCostsInternal(z, y) / 1e6;

pCosts(z, "Export revenues with internal zones: $m", y) =
  pExportRevenuesInternal(z, y) / 1e6;

pCosts(z, "Trade shared benefits: $m", y) =
  pTradeSharedBenefits(z, y) / 1e6;

pCosts(z, "Import costs with external zones: $m", y) =
  vYearlyImportExternalCost.l(z, y) / 1e6;

* Negative sign ensures revenues reduce total cost, matching both the internal
* export line above and base.gms:679, where the objective takes
* vYearlyImportExternalCost - vYearlyExportExternalCost.
pCosts(z, "Export revenues with external zones: $m", y) =
  - vYearlyExportExternalCost.l(z, y) / 1e6;

* CBAM levy (zero unless the optional levy files are supplied): booked to the EU importer for
* internal lines and imports, to the exporting zone for exports to an external EU zone.
pCosts(z, "CBAM levy: $m", y) =
  vYearlyCBAMCost.l(z, y) / 1e6;

* Discounted weighted yearly costs by zone
pDiscountedWeightedCosts(z, sumhdr, y) =
    pCosts(z, sumhdr, y) * pRR(y) * pWeightYear(y);

* Cost
pNetPresentCost(z, sumhdr) =
    sum(y, pDiscountedWeightedCosts(z, sumhdr, y));

* ---------------------------------------------------------

* Cost by country and year 
pCostsCountry(c,sumhdr,y) = sum(z$(zcmap(z,c)), pCosts(z,sumhdr,y));                                        

* ---------------------------------------------------------
* System-level cost summary
* ---------------------------------------------------------
* Aggregates all zone-level costs into a single system-wide
* metric across the entire time horizon.
*
* - pNetPresentCostSystem(sumhdr):
*     Weighted sum of all zone-level costs
*     Units: million $ (after scaling)
*
* - "NPV of system cost: $m":
*     The model's computed Net Present Value of system costs
*     Directly taken from optimization variable vNPVCost
* ---------------------------------------------------------

pCostsSystem(sumhdr, y) = sum(z, pCosts(z, sumhdr, y));

* pNetPresentCostSystem(sumhdr) = sum((y,z), pCosts(z,sumhdr,y) * pRR(y) * pWeightYear(y));
pNetPresentCostSystem(sumhdr) = sum(z, pNetPresentCost(z,sumhdr));

pNetPresentCostSystem("NPV of system cost: $m") = vNPVCost.l/1e6;

* ---------------------------------------------------------

* Annual average cost benchmarks ($/MWh) without discounting:
* divide yearly costs by the matching energy basis.
pCostsPerMWh(z,sumhdr,y)$pDemandEnergyZone(z,y) =
    pCosts(z,sumhdr,y)*1e6 / (pDemandEnergyZone(z,y) * 1e3);

pCostsCountryPerMWh(c,sumhdr,y) =
    1e6 * pCostsCountry(c,sumhdr,y) / (pDemandEnergyCountry(c,y) * 1e3);

pCostsSystemPerMWh(sumhdr,y) = 
    1e6 * pCostsSystem(sumhdr, y) / (pDemandEnergySystem(y) * 1e3);

* Discount zonal demand over the horizon; convert GWh -> MWh via 1e3
* and apply both the discount rate (pRR) and scenario weight (pWeightYear).
pDiscountedDemandZoneMWh(z) =
    sum(y, pDemandEnergyZone(z,y) * 1e3 * pRR(y) * pWeightYear(y));

pDiscountedDemandCountryMWh(c) =
    sum(zcmap(z,c), pDiscountedDemandZoneMWh(z));

pDiscountedDemandSystemMWh =
    sum(z, pDiscountedDemandZoneMWh(z));
    
* Divide the discounted cost ledger by discounted demand to express
* each zonal cost component as an average $/MWh metric.
pNetPresentCostPerMWh(z,sumhdr)$pDiscountedDemandZoneMWh(z) =
    pNetPresentCost(z,sumhdr) * 1e6 / pDiscountedDemandZoneMWh(z);

* Country totals reuse the zonal discounted costs and demands,
* aggregating before taking the ratio so shared demand weights apply.
pNetPresentCostCountryPerMWh(c,sumhdr)$pDiscountedDemandCountryMWh(c) =
    1e6 * sum(zcmap(z,c), pNetPresentCost(z,sumhdr)) / pDiscountedDemandCountryMWh(c);

* System-wide average cost: sum of discounted zonal costs divided by
* the discounted system demand (sum of zonal denominators).
pNetPresentCostSystemPerMWh(sumhdr)$pDiscountedDemandSystemMWh =
    (pNetPresentCostSystem(sumhdr) * 1e6) / pDiscountedDemandSystemMWh;

* ---------------------------------------------------------
* Fuel costs and consumption [$m, PJ] by zone and country
* ---------------------------------------------------------
* Calculates annual fuel expenditures and consumption
* based on generation output, heat rates, and fuel prices.
* Results are stored at both zonal and country aggregation levels.
* ---------------------------------------------------------

pFuelCosts(z,f,y) = sum((gzmap(g,z),gfmap(g,f),zcmap(z,c),q,d,t), vPwrOut.l(g,f,q,d,t,y)*pHours(q,d,t)*pFuelPrice(c,f,y)*pHeatRate(g,f))/1e6;
pFuelConsumption(z,f,y) = vFuel.l(z,f,y)/1e6;

pFuelCostsCountry(c,f,y) = sum(zcmap(z,c), pFuelCosts(z,f,y));
pFuelConsumptionCountry(c,f,y) = sum(zcmap(z,c), pFuelConsumption(z,f,y));

* ============================================================
* 3. ENERGY BALANCE
* ============================================================

* ---------------------------------------------------------
* Energy generation by plant, technology-fuel, and country
* ---------------------------------------------------------
* Calculates annual electricity generation (TWh) from model
* outputs at different aggregation levels:
*   - pEnergyPlant: plant-level generation
*   - pEnergyTechFuel / pEnergyTechFuelCountry: by technology and fuel, zonal and country
*   - pEnergyTechFuelComplete: tech-fuel generation plus balance components
*   - pEnergyFuel / pEnergyFuelCountry: by fuel, zonal and country
* ---------------------------------------------------------

pEnergyPlant(zgmap(z,g),y) = sum((gfmap(g,f),q,d,t), vPwrOut.l(g,f,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyFuel(z,f,y) = sum((gzmap(g,z),gfmap(g,f),q,d,t), vPwrOut.l(g,f,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyFuelCountry(c,f,y) = sum(zcmap(z,c), pEnergyFuel(z,f,y));

* Energy balance including demand slack, surplus, and exchanges
pEnergyFuelComplete(z,f,y) = pEnergyFuel(z,f,y);
pEnergyFuelComplete(z,"UnmetDemand",y) = sum((q,d,t), vUSE.l(z,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyFuelComplete(z,"Surplus",y) = sum((q,d,t), vSurplus.l(z,q,d,t,y)*pHours(q,d,t))/1e3;
* Flows with every connected zone (alias z2), hubs without demand included
pEnergyFuelComplete(z,"Imports",y) = sum((sTopology(z2,z),q,d,t), vFlow.l(z2,z,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyFuelComplete(z,"Imports External",y) = sum((zext,q,d,t), vYearlyImportExternal.l(z,zext,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyFuelComplete(z,"Exports",y) = -sum((sTopology(z,z2),q,d,t), vFlow.l(z,z2,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyFuelComplete(z,"Exports External",y) = -sum((zext,q,d,t), vYearlyExportExternal.l(z,zext,q,d,t,y)*pHours(q,d,t))/1e3;

pEnergyTechFuel(z,tech,f,y) = sum((gzmap(g,z),gtechmap(g,tech),gfmap(g,f),q,d,t), vPwrOut.l(g,f,q,d,t,y)*pHours(q,d,t))/1e3;
pEnergyTechFuelCountry(c,tech,f,y) = sum(zcmap(z,c), pEnergyTechFuel(z,tech,f,y));
* Copy slack components under synthetic technology "EnergyBalance"
pEnergyTechFuelComplete(z,tech,f,y) = pEnergyTechFuel(z,tech,f,y);
pEnergyTechFuelComplete(z,"EnergyBalance",fEnergyBalance,y) = pEnergyFuelComplete(z,fEnergyBalance,y);


* ---------------------------------------------------------
* Utilization factors by plant, technology, fuel, and country
* ---------------------------------------------------------
* Computes average utilization (capacity factor) as the ratio
* of generated energy to available capacity and hours:
*   - pUtilizationPlant / pUtilizationTech: plant-level 
*     and tech-level capacity factors
*   - pUtilizationFuel / pUtilizationTechFuel: by fuel and tech-fuel at zone level
*   - pUtilizationFuelCountry / pUtilizationTechFuelCountry: 
*     by fuel and tech-fuel at country level
* ---------------------------------------------------------


* Plant-level utilization (capacity factor, annual average)
pUtilizationPlant(zgmap(z,g),y)$vCap.l(g,y) =
  sum((gfmap(g,f), q, d, t), vPwrOut.l(g,f,q,d,t,y) * pHours(q,d,t))
  / vCap.l(g,y) / 8760;

* Technology-level utilization (capacity factor, annual average)
pUtilizationTech(z, tech, y)$sum((zgmap(z,g), gfmap(g,f), gtechmap(g,tech))$vCap.l(g,y), vCap.l(g,y)) =
  sum((zgmap(z,g), gfmap(g,f), gtechmap(g,tech), q, d, t)$vCap.l(g,y),
    vPwrOut.l(g,f,q,d,t,y) * pHours(q,d,t))
  / sum((zgmap(z,g), gfmap(g,f), gtechmap(g,tech))$vCap.l(g,y), vCap.l(g,y))
  / 8760;

* Fuel-level utilization (capacity factor, annual average)
pUtilizationFuel(z, f, y)$(pCapacityFuel(z, f, y)) =
  pEnergyFuel(z, f, y)
  / (pCapacityFuel(z, f, y) * sum((q, d, t), pHours(q, d, t)))
  * 1000;

* Technology-fuel-level utilization (capacity factor, annual average)
pUtilizationTechFuel(z, tech, f, y)$(pCapacityTechFuel(z, tech, f, y)) =
  pEnergyTechFuel(z, tech, f, y)
  / (pCapacityTechFuel(z, tech, f, y) * sum((q, d, t), pHours(q, d, t)))
  * 1000;

* Country-level fuel utilization (capacity factor, annual average)
pUtilizationFuelCountry(c, f, y)$(pCapacityFuelCountry(c, f, y)) =
  pEnergyFuelCountry(c, f, y)
  / (pCapacityFuelCountry(c, f, y) * sum((q, d, t), pHours(q, d, t)))
  * 1000;

* Country-level technology-fuel utilization (capacity factor, annual average)
pUtilizationTechFuelCountry(c, tech, f, y)$(pCapacityTechFuelCountry(c, tech, f, y)) =
  pEnergyTechFuelCountry(c, tech, f, y)
  / (pCapacityTechFuelCountry(c, tech, f, y) * sum((q, d, t), pHours(q, d, t)))
  * 1000;


* ---------------------------------------------------------
* Energy balance [GWh] by zone and country
* ---------------------------------------------------------
* Accounts for demand (electricity and H2), production,
* unmet demand, surplus generation, imports/exports,
* and net interchange, with aggregation to country level.
* ---------------------------------------------------------

pEnergyBalance(z, "Demand: GWh", y) =
  sum((q, d, t), pDemandData(z, q, d, y, t) * pHours(q, d, t) * pEnergyEfficiencyFactor(z, y)) / 1e3;

pEnergyBalance(z, "Demand H2: GWh", y) =
  (sum((h2zmap(hh, z), q, d, t), vH2PwrIn.l(hh, q, d, t, y) * pHours(q, d, t)) / 1e3) $ (fEnableH2Production + 1e-6);

pEnergyBalance(z, "Total Demand: GWh", y) =
  pEnergyBalance(z, "Demand: GWh", y) + pEnergyBalance(z, "Demand H2: GWh", y);

pEnergyBalance(z, "Total production: GWh", y) =
  sum(gzmap(g, z), pEnergyPlant(z, g, y));

pEnergyBalance(z, "Unmet demand: GWh", y) =
  sum((q, d, t), vUSE.l(z, q, d, t, y) * pHours(q, d, t)) / 1e3;

pEnergyBalance(z, "Surplus generation: GWh", y) =
  sum((q, d, t), vSurplus.l(z, q, d, t, y) * pHours(q, d, t)) / 1e3;

pEnergyBalance(z, "Imports exchange: GWh", y) =
  (sum((sTopology(z, z2), q, d, t), vFlow.l(z2, z, q, d, t, y) * pHours(q, d, t))
   + sum((zext, q, d, t), vYearlyImportExternal.l(z, zext, q, d, t, y) * pHours(q, d, t))) / 1e3;

pEnergyBalance(z, "Exports exchange: GWh", y) =
  (sum((sTopology(z, z2), q, d, t), vFlow.l(z, z2, q, d, t, y) * pHours(q, d, t))
   + sum((zext, q, d, t), vYearlyExportExternal.l(z, zext, q, d, t, y) * pHours(q, d, t))) / 1e3;

pEnergyBalance(z, "Net interchange: GWh", y) =
  pEnergyBalance(z, "Imports exchange: GWh", y) - pEnergyBalance(z, "Exports exchange: GWh", y);

pEnergyBalance(z, "Net interchange Ratio: GWh", y) $ pEnergyBalance(z, "Demand: GWh", y) =
  pEnergyBalance(z, "Net interchange: GWh", y) / pEnergyBalance(z, "Demand: GWh", y);

pEnergyBalanceCountry(c,dshdr,y) = sum(z$(zcmap(z,c)), pEnergyBalance(z,dshdr,y));


*--- H2 Demand-Supply Balance
pEnergyBalanceH2(z,"Demand H2: GWh",y)   =(sum( (h2zmap(hh,z), q,d,t), vH2PwrIn.l(hh,q,d,t,y)*pHours(q,d,t))/1000)$fEnableH2Production+1e-6; 
pEnergyBalanceH2(z,"Production H2: mmBTU",           y)        =sum( (h2zmap(hh,z), q,d,t), vH2PwrIn.l(hh,q,d,t,y)*pHours(q,d,t)*pH2Data(hh,"HeatRate"))$fEnableH2Production+1e-6;
pEnergyBalanceH2(z,"External Demand H2: mmBTU",         y)        =sum(q,pExternalH2(z,q,y)       )$fEnableH2Production+1e-6;
pEnergyBalanceH2(z,"Unmet External Demand H2: mmBTU",   y)        =sum(q,vUnmetExternalH2.l(z,q,y))$fEnableH2Production+1e-6;
pEnergyBalanceH2(z,"H2 Power: mmBTU",       y)        =sum(q,vFuelH2Quarter.l(z,q,y)  )$fEnableH2Production+1e-6;

pEnergyBalanceCountryH2(c,dsH2hdr,y) = sum(z$(zcmap(z,c)), pEnergyBalanceH2(z,dsH2hdr,y));

* ============================================================
* 4. ENERGY DISPATCH
* ============================================================

* ---------------------------------------------------------
* Hourly dispatch reporting: plant, fuel, and zone level
* ---------------------------------------------------------
* - pDispatchPlant: plant-level hourly generation and reserve [MW]
* - pDispatchFuel: fuel-level hourly generation [MW]
* - pDispatch: zone-level hourly imports, exports, unmet demand, storage charge, and demand [MW]
* ---------------------------------------------------------

pDispatchPlant(z, y, q, d, g, t, "Generation")$zgmap(z, g) = sum(gfmap(g, f), vPwrOut.l(g, f, q, d, t, y));
pDispatchPlant(z, y, q, d, g, t, "Reserve")$zgmap(z, g) = vSpinningReserve.l(g, q, d, t, y);

pDispatchFuel(z, y, q, d, f, t) = sum((gzmap(g, z), gfmap(g, f)), vPwrOut.l(g, f, q, d, t, y));
pDispatchTechFuel(z, y, q, d, tech, f, t) =
  sum((gzmap(g, z), gtechmap(g, tech), gfmap(g, f)), vPwrOut.l(g, f, q, d, t, y));

pDispatch(z, y, q, d, "Imports", t) = sum(sTopology(z, z2), vFlow.l(z2, z, q, d, t, y)) + sum(zext, vYearlyImportExternal.l(z, zext, q, d, t, y));
pDispatch(z, y, q, d, "Exports", t) = -sum(sTopology(z, z2), vFlow.l(z, z2, q, d, t, y)) - sum(zext, vYearlyExportExternal.l(z, zext, q, d, t, y));
pDispatch(z, y, q, d, "Unmet demand", t) = vUSE.l(z, q, d, t, y);
pDispatch(z, y, q, d, "Storage Charge", t) = -sum(zgmap(z, st), vStorInj.l(st, q, d, t, y));
pDispatch(z, y, q, d, "Demand", t) = pDemandData(z, q, d, y, t) * pEnergyEfficiencyFactor(z, y);

* ============================================================
* 5. RESERVES
* ============================================================

* ---------------------------------------------------------
* Spinning reserve and reserve margin reporting
* ---------------------------------------------------------
* - pReserveSpinningPlantZone: annual spinning reserve provided by plant and zone [GWh]
* - pReserveSpinningFuelZone: annual spinning reserve provided by fuel and zone [GWh]
* - pReserveSpinningPlantCountry: annual spinning reserve provided by plant and country [GWh]
* - pReserveMargin / pReserveMarginCountry: peak demand, total firm capacity, and reserve margin by zone/country
* ---------------------------------------------------------

pReserveSpinningPlantZone(zgmap(z,g),y) = sum((q,d,t), vSpinningReserve.l(g,q,d,t,y)*pHours(q,d,t))/1e3 ;
pReserveSpinningFuelZone(z,f,y) = sum((gzmap(g,z),gfmap(g,f),q,d,t), vSpinningReserve.l(g,q,d,t,y)*pHours(q,d,t))/1e3 ;
pReserveSpinningTechFuelZone(z,tech,f,y) =
  sum((gzmap(g,z),gtechmap(g,tech),gfmap(g,f),q,d,t), vSpinningReserve.l(g,q,d,t,y)*pHours(q,d,t))/1e3 ;
pReserveSpinningPlantCountry(c,g,y)=  sum((zcmap(z,c),zgmap(z,g)), pReserveSpinningPlantZone(z,g,y));
pReserveSpinningTechFuelCountry(c,tech,f,y) =
  sum(zcmap(z,c), pReserveSpinningTechFuelZone(z,tech,f,y));

pReserveMargin(z,"Peak demand: MW",y) = smax((q,d,t), pDemandData(z,q,d,y,t)*pEnergyEfficiencyFactor(z,y));
* Firm capacity as counted in the planning reserve constraints of base.gms. When sStorageCreditHours > 0,
* storage counts its credit times the lower of its power and its energy over sStorageCreditHours (the two
* bounds of vFirmStor); otherwise, like every other plant, its credit times its power
pReserveMargin(z,"TotalFirmCapacity",y) =
   sum(zgmap(z,g)$(not (st(g) and sStorageCreditHours > 0)), pCapacityCredit(g,y)*vCap.l(g,y))
 + sum(zgmap(z,st)$(sStorageCreditHours > 0), pCapacityCredit(st,y)*min(vCap.l(st,y), vCapStor.l(st,y)/sStorageCreditHours));
pReserveMargin(z,"ReserveMargin",y)$(pReserveMargin(z,"TotalFirmCapacity",y)) = pReserveMargin(z,"TotalFirmCapacity",y)/pReserveMargin(z,"Peak demand: MW",y)  ;             

pReserveMarginCountry(c,"Peak demand: MW",y) =   pCapacitySummaryCountry(c,"Peak demand: MW"       ,y);
pReserveMarginCountry(c,"TotalFirmCapacity",y) = sum(zcmap(z,c), pReserveMargin(z,"TotalFirmCapacity",y));
pReserveMarginCountry(c,"ReserveMargin",y)$(pReserveMarginCountry(c,"TotalFirmCapacity",y)) = pReserveMarginCountry(c,"TotalFirmCapacity",y)/ pReserveMarginCountry(c,"Peak demand: MW",y)  ;   

* ============================================================
* 6. INTERCONNECTIONS
* ============================================================

* ---------------------------------------------------------
* Internal zones: interchange, utilization, losses, congestion
* ---------------------------------------------------------
* - pInterchange / pInterchangeCountry: net interchange flow [GWh]
* - pInterconUtilization: utilization of transfer capacity [%]
* - pLossesTransmission / pLossesTransmissionCountry: transmission losses [GWh]
* - isCongested / pCongestionShare: binary indicator and share of time congested
* ---------------------------------------------------------

* Annual interchange between internal zones [GWh]
pInterchange(sTopology(z, z2), y) =
  sum((q, d, t), vFlow.l(z, z2, q, d, t, y) * pHours(q, d, t)) / 1e3;


* Utilization of interconnection throughout modeling horizon [%]
pInterconUtilization(sTopology(z, z2), y)$pInterchange(z, z2, y) =
  1e3 * pInterchange(z, z2, y)
  / sum((q, d, t),
    (pTransferLimit(z, z2, q, y)
     + vNewTransmissionLine.l(z, z2, y)
       * max(pNewTransmission(z, z2, "CapacityPerLine"),
         pNewTransmission(z2, z, "CapacityPerLine"))
       * fAllowTransferExpansion)
    * pHours(q, d, t)
    );

* Transmission losses between internal zones in MWh per zone
pLossesTransmission(z, y) =
  sum((sTopology(z, z2), q, d, t),
    vFlow.l(z2, z, q, d, t, y) * pLossFactorInternal(z, z2, y) * pHours(q, d, t)
  );

* Country-level interchange and losses
alias (zcmap, zcmap2);

pInterchangeCountry(c, c2, y) =
  sum((zcmap(z, c), zcmap2(z2, c2), sMapConnectedZonesDiffCountries(z2, z)),
    pInterchange(z, z2, y)
  );

pLossesTransmissionCountry(c, y) =
  sum(zcmap(z, c), pLossesTransmission(z, y));

* Binary indicator for congestion per time step
isCongested(z, z2, q, d, t, y)$(
  sTopology(z, z2)
  and abs(
    vFlow.l(z, z2, q, d, t, y)
    - (
      pTransferLimit(z, z2, q, y)
      + vNewTransmissionLine.l(z, z2, y)
        * max(pNewTransmission(z, z2, "CapacityPerLine"),
          pNewTransmission(z2, z, "CapacityPerLine"))
        * fAllowTransferExpansion
      )
    ) < 1e-5
) = 1;

* Percentage of time (weighted by pHours) when the line is congested
pCongestionShare(sTopology(z, z2), y) =
  sum((q, d, t), isCongested(z, z2, q, d, t, y) * pHours(q, d, t))
  / sum((q, d, t), pHours(q, d, t));


* ---------------------------------------------------------
* External zones: imports and exports
* ---------------------------------------------------------
* - pHourlyInterchangeExternal / pYearlyInterchangeExternal: hourly and annual imports/exports [GWh]
* - pInterchangeExternalExports / pInterconUtilizationExternalExports: exports and line utilization [%]
* - pInterchangeExternalImports / pInterconUtilizationExternalImports: imports and line utilization [%]
* - pHourlyInterchangeExternalCountry / pYearlyInterchangeExternalCountry: aggregated country-level interchange [GWh]
* ---------------------------------------------------------

set thrd / Imports, Exports /;
set isExternal / Internal, External /;

* Hourly interchange with external zones [MW]
pHourlyInterchangeExternal(z, y, q, d, "Imports", t) =
  sum(zext, vYearlyImportExternal.l(z, zext, q, d, t, y));

pHourlyInterchangeExternal(z, y, q, d, "Exports", t) =
  sum(zext, vYearlyExportExternal.l(z, zext, q, d, t, y));

* Hourly flow on each line [MW]: internal lines by direction, external interconnections by neighbour
pHourlyFlow(sTopology(z, z2), y, q, d, t) = vFlow.l(z, z2, q, d, t, y);

pHourlyFlowExternal(z, zext, y, q, d, "Imports", t) = vYearlyImportExternal.l(z, zext, q, d, t, y);
pHourlyFlowExternal(z, zext, y, q, d, "Exports", t) = vYearlyExportExternal.l(z, zext, q, d, t, y);

* Annual interchange with external zones [GWh]
pYearlyInterchangeExternal(z, thrd, y) =
  sum((q, d, t), pHourlyInterchangeExternal(z, y, q, d, thrd, t) * pHours(q, d, t)) / 1e3;

* Annual exports and imports with external zones [GWh]
pInterchangeExternalExports(z, zext, y) =
  sum((q, d, t), vYearlyExportExternal.l(z, zext, q, d, t, y) * pHours(q, d, t)) / 1e3;

pInterchangeExternalImports(zext, z, y) =
  sum((q, d, t), vYearlyImportExternal.l(z, zext, q, d, t, y) * pHours(q, d, t)) / 1e3;

* Utilization of external interconnections [%]
pInterconUtilizationExternalExports(z, zext, y)$pInterchangeExternalExports(z, zext, y) =
  1e3 * pInterchangeExternalExports(z, zext, y)
  / sum((q, d, t), (pExtTransferLimitOut(z, zext, q, y) + pAdditionalTransmissionCapacityExt(z, zext, y)) * pHours(q, d, t));

pInterconUtilizationExternalImports(zext, z, y)$pInterchangeExternalImports(zext, z, y) =
  1e3 * pInterchangeExternalImports(zext, z, y)
  / sum((q, d, t), (pExtTransferLimitIn(z, zext, q, y) + pAdditionalTransmissionCapacityExt(z, zext, y)) * pHours(q, d, t));

* Country-level hourly and annual interchange with external zones
pHourlyInterchangeExternalCountry(c, y, q, d, thrd, t) =
  sum(zcmap(z, c), pHourlyInterchangeExternal(z, y, q, d, thrd, t));

pYearlyInterchangeExternalCountry(c, thrd, y) =
  sum(zcmap(z, c), pYearlyInterchangeExternal(z, thrd, y));

* ---------------------------------------------------------
* Net import by zone and source zone type
* ---------------------------------------------------------
* Calculates net import (imports - exports) for each zone from
* every other zone, distinguishing between internal and external zones.
* Positive values indicate net imports, negative values indicate net exports.
* ---------------------------------------------------------

* Net import from internal zones
* pInterchange(z, z2, y) is the flow from z to z2, already in GWh.
* The net import of z from z2 is what came in less what went out, so both legs are
* subtracted. Both directions of a corridor are solved and published, and keeping only
* one of them reports a gross flow as if it were the net. pInterchange is zero off
* sTopology, so the single condition below covers either direction being declared.
pNetImport(z, z2, y, "Internal")$(sTopology(z, z2) or sTopology(z2, z)) =
  pInterchange(z2, z, y) - pInterchange(z, z2, y);

* Net import from external zones
* Net import from zext to z = imports from zext - exports to zext.
* Both legs are already in GWh (see their definitions above), so neither is rescaled
* here. Applying a /1e3 to the export term alone annihilates it and publishes a net
* exporter as a net importer.
pNetImport(z, zext, y, "External") =
  pInterchangeExternalImports(zext, z, y) - pInterchangeExternalExports(z, zext, y);

* ============================================================
* 7. EMISSIONS
* ============================================================

* ---------------------------------------------------------
* Emissions reporting: zone, country, and marginal costs
* ---------------------------------------------------------
* - pEmissionsZone: total CO2 emissions [Mt] by zone and year
* - pEmissionsIntensityZone: CO2 intensity [tCO2/GWh] by zone and year
* - pEmissionsCountrySummary: total and backstop CO2 emissions [Mt] by country and year
* - pEmissionsIntensityCountry: CO2 intensity [tCO2/GWh] by country and year
* - pEmissionMarginalCosts / pEmissionMarginalCostsCountry: marginal cost of emission constraints [USD/tCO2]
* ---------------------------------------------------------

pEmissionsZone(z,y)                                                     =  vZonalEmissions.l(z,y)/1e6 ;
pEmissionsIntensityZone(z,y)$pEnergyBalance(z,"Total production: GWh",y) = 1e-3*pEmissionsZone(z,y)/pEnergyBalance(z,"Total production: GWh",y);
pEmissionsCountrySummary(c,"Emissions: mm tCO2eq",y)                               = sum(zcmap(z,c), pEmissionsZone(z,y));
pEmissionsCountrySummary(c,"CO2backstopEmissions: mm tCO2eq",y)                    = vYearlyCO2backstop.l(c,y)/1e6;
pEmissionsIntensityCountry(c,y)$pEnergyBalanceCountry(c,"Total production: GWh",y) = 1e-3*sum(zcmap(z,c), vZonalEmissions.l(z,y))/pEnergyBalanceCountry(c,"Total production: GWh",y);

pEmissionMarginalCosts(y) $(pWeightYear(y))                  = -eTotalEmissionsConstraint.M(y)/pRR(y)/pWeightYear(y);
pEmissionMarginalCostsCountry(c,y) $(pWeightYear(y))         = -eEmissionsCountry.M(c,y)/pRR(y)/pWeightYear(y);  

* ============================================================
* 8. PRICES
* ============================================================
* ---------------------------------------------------------
* Average yearly electricity prices at zone and country level
* ---------------------------------------------------------
* Calculates demand-weighted consumer prices, export/import
* prices weighted by actual flows (internal & external),
* and hub prices. Aggregates results to country averages
* using zonal weights and interconnection flows.
* ---------------------------------------------------------

* Average yearly price paid by consumers, weighted by demand
pPrice(z,y)$pEnergyBalance(z,"Demand: GWh",y) = 1e-3*sum((q,d,t),pHourlyPrice(z,q,d,t,y)*pDemandData(z,q,d,y,t)*pHours(q,d,t)*pEnergyEfficiencyFactor(z,y))
                                                     /pEnergyBalance(z,"Demand: GWh",y) ;

Parameter
  pFlowMWSum(z,z2,y)    "Sum of hourly MW flows over the year (used for weights)"
  pFlowMWh(z,z2,y)      "Annual energy flow between zones [MWh]"
;

pFlowMWSum(z,z2,y) = sum(sFlow(z,z2,q,d,t,y),vFlow.l(z,z2,q,d,t,y));
pFlowMWh(z,z2,y) = sum(sFlow(z,z2,q,d,t,y),vFlow.l(z,z2,q,d,t,y)*pHours(q,d,t));

* Average price of exports and imports, weighted by actual flows on the lines.
* Flows are taken with every connected zone (alias z2), hubs without demand included.
pPriceExport(z,y) $(sum(z2, pFlowMWh(z,z2,y))  > 0) = (sum((sTopology(z,z2),q,d,t),  pHourlyPrice(z,q,d,t,y) *vFlow.l(z,z2,q,d,t,y)*pHours(q,d,t))
                                                           + sum((zext,q,d,t), vYearlyExportExternal.l(z,zext,q,d,t,y) * pTradePriceExport(zext,q,d,y,t) * pHours(q,d,t)))
                                                         /(sum(z2, pFlowMWh(z,z2,y))+ sum((zext,q,d,t), vYearlyExportExternal.l(z,zext,q,d,t,y)* pHours(q,d,t)));

pPriceImport(z,y) $(sum(z2, pFlowMWh(z2,z,y))  > 0) = (sum((sTopology(z2,z),q,d,t),  pHourlyPrice(z2,q,d,t,y)*vFlow.l(z2,z,q,d,t,y)*pHours(q,d,t))
                                                            + sum((zext,q,d,t), vYearlyImportExternal.l(z,zext,q,d,t,y) * pTradePrice(zext,q,d,y,t) * pHours(q,d,t)))
                                                         /(sum(z2, pFlowMWh(z2,z,y))+ sum((zext,q,d,t), vYearlyImportExternal.l(z,zext,q,d,t,y)  * pHours(q,d,t)));

* Average price at the hub, weighted by actual flows on the lines (TODO: check not with pHours)
pPriceHub(Zt,y)$(sum(z2, pFlowMWSum(Zt,z2,y))   > 0) = sum((sTopology(Zt,z2),q,d,t), pHourlyPrice(Zt,q,d,t,y)*vFlow.l(Zt,z2,q,d,t,y))
                                                         /sum(z2, pFlowMWSum(Zt,z2,y));

* Average yearly price paid by consumers, weighted by demand
pPriceCountry(c,y)$pEnergyBalanceCountry(c,"Demand: GWh",y) = sum(zcmap(z,c), pPrice(z,y)*pEnergyBalance(z,"Demand: GWh",y))/pEnergyBalanceCountry(c,"Demand: GWh",y);

* ---------------------------------------------------------
* Country-level interconnection energy flows [MWh]
* ---------------------------------------------------------
* Aggregated annual energy exchanged between a country and its 
* neighboring countries, used as weights to compute average 
* export and import prices:
*   - pCountryExportFlowMWh: total export energy from country c
*   - pCountryImportFlowMWh: total import energy into country c
* ---------------------------------------------------------

Parameter 
    pCountryExportFlowMWh(c,y) "Annual exported energy [MWh] from country c"
    pCountryImportFlowMWh(c,y) "Annual imported energy [MWh] into country c";

pCountryExportFlowMWh(c,y) = sum((zcmap(z,c), sMapConnectedZonesDiffCountries(z,z2)), pFlowMWh(z,z2,y));

pPriceExportCountry(c,y)$(pCountryExportFlowMWh(c,y) > 0) =
    sum((zcmap(z,c), sMapConnectedZonesDiffCountries(z,z2),q,d,t),
        pHourlyPrice(z,q,d,t,y)*vFlow.l(z,z2,q,d,t,y)*pHours(q,d,t))
    / pCountryExportFlowMWh(c,y);

pCountryImportFlowMWh(c,y) = sum((zcmap(z,c), sMapConnectedZonesDiffCountries(z2,z)), pFlowMWh(z2,z,y));

pPriceImportCountry(c,y)$(pCountryImportFlowMWh(c,y) > 0) =
    sum((zcmap(z,c), sMapConnectedZonesDiffCountries(z2,z),q,d,t),
        pHourlyPrice(z2,q,d,t,y)*vFlow.l(z2,z,q,d,t,y)*pHours(q,d,t))
    / pCountryImportFlowMWh(c,y);



* ============================================================
* 9. SPECIAL TECHNOLOGIES
* ============================================================
* ---------------------------------------------------------
* CSP, PV+Storage, and Generic Storage balances and components
* ---------------------------------------------------------
* Tracks technology-specific balances and installed components:
*   - pCSPBalance: thermal, storage input/output, and power output by CSP
*   - pCSPComponents: thermal field, storage, power block, solar multiple, storage hours
*   - pPVwSTOBalance: PV output, storage input/output, storage losses and levels for PV+storage systems
*   - pPVwSTOComponents: PV capacity, storage MW/MWh, storage hours
*   - pStorageBalance: input, output, losses, net change, and storage level for generic storage
*   - pStorageComponents: installed MW, MWh, and storage hours
* ---------------------------------------------------------

pCSPBalance(y, g,q,d,"Thermal output",t) = vThermalOut.l(g,q,d,t,y);
pCSPBalance(y,cs,q,d,"Storage Input" ,t) = vStorInj.l(cs,q,d,t,y);
pCSPBalance(y,cs,q,d,"Storage Output",t) = vStorOut.l(cs,q,d,t,y);
pCSPBalance(y,cs,q,d,"Power Output"  ,t) = sum(gfmap(cs,f), vPwrOut.l(cs,f,q,d,t,y));

pCSPComponents(g, "Thermal Field: WM" ,y) = vCapTherm.l(g,y);
pCSPComponents(cs,"Storage: MWh"      ,y) = vCapStor.l(cs,y);
pCSPComponents(cs,"Power Block: MW"   ,y) = vCap.l(cs,y);
pCSPComponents(g, "Solar Multiple"    ,y) = vCapTherm.l(g,y)/max(vCap.l(g,y),1);
pCSPComponents(cs,"Storage Hours: hrs",y) = vCapStor.l(cs,y)/max(vCap.l(cs,y),1);

pPVwSTOBalance(y,q,d,so, "PV output"     ,t) = sum(gfmap(so,f), vPwrOut.l(so,f,q,d,t,y));
pPVwSTOBalance(y,q,d,stp,"Storage Input" ,t) = vStorInj.l(stp,q,d,t,y);
pPVwSTOBalance(y,q,d,stp,"Storage output",t) = sum(gfmap(stp,f), vPwrOut.l(stp,f,q,d,t,y));
pPVwSTOBalance(y,q,d,stp,"Storage Losses",t) = (1-pStorageData(stp,"Efficiency"))*vStorInj.l(stp,q,d,t,y);
pPVwSTOBalance(y,q,d,stp,"Storage level" ,t) = vStorage.l(stp,q,d,t,y);

pPVwSTOComponents(so, "PV Plants"           ,y) = vCap.l(so,y);
pPVwSTOComponents(stp,"Storage Capacity MW" ,y) = vCap.l(stp,y);
pPVwSTOComponents(stp,"Storage Capacity MWh",y) = vCapStor.l(stp,y);
pPVwSTOComponents(stp,"Storage Hours"       ,y) = vCapStor.l(stp,y)/max(vCap.l(stp,y),1);

pStorageBalance(y,stg,q,d,"Storage Input"     ,t) = vStorInj.l(stg,q,d,t,y);
pStorageBalance(y,stg,q,d,"Storage Output"    ,t) = sum(gfmap(stg,f), vPwrOut.l(stg,f,q,d,t,y));
pStorageBalance(y,stg,q,d,"Storage Losses"    ,t) = (1-pStorageData(stg,"Efficiency"))*vStorInj.l(stg,q,d,t,y);
pStorageBalance(y,stg,q,d,"Net Storage Change",t) = vStorNet.l(stg,q,d,t,y);
pStorageBalance(y,stg,q,d,"Storage Level"     ,t) = vStorage.l(stg,q,d,t,y);

pStorageComponents(stg,"Storage Capacity: MW",y) = vCap.l(stg,y);
pStorageComponents(stg,"Storage Capacity: MWh"  ,y) = vCapStor.l(stg,y);
pStorageComponents(stg,"Storage Hours"         ,y) = vCapStor.l(stg,y)/max(vCap.l(stg,y),1);

* ---------------------------------------------------------
* Zonal solar energy, value, and cost indicators
* ---------------------------------------------------------
* Computes solar power output, annual energy, market value,
* and levelized cost of solar at the zonal level:
*   - pSolarPower: hourly solar generation
*   - pSolarEnergyZone: total annual solar energy (MWh)
*   - pSolarValueZone: average market value of solar ($/MWh)
*   - pSolarCost: levelized cost of solar based on Investment costs ($/MWh)
* ---------------------------------------------------------

set PVtech(tech) / PV, PVwSTO /;
Parameter pSolarEnergyZone(z,y);

pSolarPower(z,q,d,t,y) = sum((gzmap(g,z),gtechmap(g,PVtech),gfmap(g,f)), vPwrOut.l(g,f,q,d,t,y));
pSolarEnergyZone(z,y) = sum((q,d,t), pSolarPower(z,q,d,t,y)*pHours(q,d,t));
pSolarValueZone(z,y)$(pSolarEnergyZone(z,y) > 0) = sum((q,d,t), pHourlyPrice(z,q,d,t,y)*pSolarPower(z,q,d,t,y))/pSolarEnergyZone(z,y);
pSolarCost(z,y)$(pSolarEnergyZone(z,y) > 0) = (sum((gzmap(ng,z),gtechmap(ng,PVtech)), pCRF(ng)*vCap.l(ng,y)*pGenData(ng,"Capex")*pCapexTrajectories(ng,y))*1e6)/pSolarEnergyZone(z,y);


* ============================================================
* 10. METRICS
* ============================================================

* ---------------------------------------------------------
* LCOE by plant [$/MWh]
* ---------------------------------------------------------

Parameter
  pPlantEnergyMWh(z,g,y) "Annual energy production by plant [MWh]"
;

* Plant-level energy denominator
pPlantEnergyMWh(z,g,y)$pEnergyPlant(z,g,y) = pEnergyPlant(z,g,y)*1e3;

* LCOE for new capacity plants (without direct spinning reserve cost)
pPlantAnnualLCOE(z,g,y)$((pPlantEnergyMWh(z,g,y)) and (pPlantEnergyMWh(z,g,y) >= 1e3)) =
    1e6 * (
        pCostsPlant(z, g, "Investment costs: $m", y)
      + pCostsPlant(z, g, "Fixed O&M: $m", y)
      + pCostsPlant(z, g, "Variable Cost: $m", y)
*      + pCostsPlant(z, g, "Spinning Reserve Cost: $m", y)
    ) / pPlantEnergyMWh(z,g,y);


* Zone-level generation cost intensity by component [$/MWh]
pGenCostsPerMWh(z,genCostCmp,y)$sum(gzmap(g,z), pEnergyPlant(z,g,y)) =
    1e6 * sum(gzmap(g,z), pCostsPlant(z, g, genCostCmp, y))
    / (sum(gzmap(g,z), pEnergyPlant(z,g,y)) * 1e3);


* ============================================================
* 11. modeltype PARAMETERS
* ============================================================

pSolverParameters("modeltype Status")               = PA.modelstat + EPS;
pSolverParameters("modeltype Time: ms")             = PA.etSolve + EPS;
pSolverParameters("Absolute gap")                = PA.objVal-PA.objEst + EPS;
pSolverParameters("Relative gap")$(PA.objVal >0) = pSolverParameters("Absolute gap")/PA.objVal + EPS;

*--- END RESULTS


$if not set OUTPUT_DIR $set OUTPUT_DIR output_csv
* create output directory

*$call /bin/sh -c "mkdir -p '%OUTPUT_DIR%'"

embeddedCode Connect:
- PythonCode:
    code: |
      import os
      os.makedirs(r"%OUTPUT_DIR%", exist_ok=True)
endEmbeddedCode


embeddedCode Connect:
- PythonCode:
    code: |
      symbols = [
        "pGeneratorTechFuel",
        "pZoneCountry",
        "pDemandEnergyZone",
        "pDemandPeakZone",
        "pCapacityPlant",
        "pNewCapacityPlant",
        "pNewCapacityTechFuel",
        "pCapacityTechFuel",
        "pNewTransmissionCapacity",
        "pTransmissionCapacity",

        "pCostsPlant",
        "pCapexInvestmentComponent",

        "pHourlyPrice",
        "pCosts",
        "pDiscountedWeightedCosts",
        "pNetPresentCostSystem",
        "pNetPresentCostSystemPerMWh",
        "pFuelCosts",
        
        "pEnergyPlant",
        "pEnergyTechFuel",
        "pEnergyTechFuelComplete",
        "pEnergyBalance",

        "pUtilizationPlant",
        "pUtilizationTechFuel",
        "pReserveSpinningPlantZone",
        
        "pInterchange",
        "pInterconUtilization",
        "pCongestionShare",
        "pNetImport",
        "pInterchangeExternalImports",
        "pInterchangeExternalExports",

        "pEmissionsZone",
        "pEmissionsIntensityZone",

        "pDispatchTechFuel",
        "pDispatch",
        
        "pPlantAnnualLCOE",
        "pGenCostsPerMWh",
        "pNetPresentCostPerMWh",
        "pCostsCountryPerMWh",
        "pCostsPerMWh",
        "pCostsCountryPerMWh",
        "pSettings"
        ]
      instructions.append(
        {'GAMSReader': {'symbols': [{'name': s} for s in symbols]}}
      )
      for s in symbols:
        instructions.append(
        {
          'CSVWriter':
          {
            'file': fr'%OUTPUT_DIR%%system.DirSep%{s}.csv',
            'name': s
          }
        })
endEmbeddedCode

* Additional outputs which can be included in epmresults according to the modelers' needs: pPVwSTOBalance,pPVwSTOComponents, pSolarValueZone, pSolarCost, pCapacityTechFuel, pUtilizationTech

$ifThenI.reportshort %REPORTSHORT% == 0
* Standard reporting - parameters used in Python postprocessing
    execute_unload 'epmresults',
      pSettings, pGeneratorTechFuel, pZoneCountry,
      pDemandEnergyZone, pDemandPeakZone,
* 1. CAPACITY
      pCapacityPlant, pCapacityTechFuel,
      pNewCapacityTechFuel,
      pTransmissionCapacity, pNewTransmissionCapacity, pNewTransmissionCapacityExt, pAdditionalTransmissionCapacityExt,
      pStorageComponents,
* 2. COSTS
      pCostsPlant, pCapexInvestmentComponent, pCapexInvestmentPlant,
      pHourlyPrice, pPrice,
      pCosts, pCostsSystem,
      pNetPresentCost, pNetPresentCostSystem, pNetPresentCostSystemPerMWh, pNetPresentCostPerMWh,
      pFuelCosts, pFuelConsumption,
      pGenCostsPerMWh,
* 3. ENERGY BALANCE
      pEnergyPlant, pEnergyTechFuel, pEnergyTechFuelComplete,
      pEnergyBalance,
      pUtilizationPlant, pUtilizationTechFuel,
* 4. ENERGY DISPATCH
      pDispatchPlant, pDispatch, pDispatchTechFuel,
* 5. RESERVES
      pReserveSpinningPlantZone, pReserveSpinningPlantCountry, pReserveMarginCountry,
* 6. INTERCONNECTIONS
      pInterchange, pInterconUtilization, pCongestionShare,
      pHourlyFlow, pHourlyFlowExternal,
      pInterchangeExternalExports, pInterchangeExternalImports, pNetImport,
      pExtTransferLimit, pTradePrice, pTradePriceExport, pCBAMLevy, pCBAMLevyExt, pCBAMLevyPaid,
* 7. EMISSIONS
      pEmissionsZone, pEmissionsIntensityZone,
* 8. METRICS
      pPlantAnnualLCOE,
      pDiscountedDemandZoneMWh, pDiscountedDemandSystemMWh,
      pCostsPerMWh, pCostsSystemPerMWh,
* 9. SOLVER PARAMETERS
      pSolverParameters,
* 10. YEAR WEIGHTS AND DISCOUNT FACTORS
      pWeightYear, pRR
;
$elseIfI.reportshort %REPORTSHORT% == 1
*  Limited reporting is used
    execute_unload 'epmresults', pCosts, pCostsFull, pEnergyBalance
    ;
$elseIfI.reportshort %REPORTSHORT% == 2
* Extensive reporting is used
    execute_unload 'epmresults',
      pSettings, pGeneratorTechFuel, pZoneCountry,
      pDemandEnergyZone, pDemandEnergyCountry, pDemandEnergySystem,
      pDemandPeakZone, pDemandPeakCountry, pDemandPeakSystem,
* 1. CAPACITY
      pCapacityPlant, pNewCapacityPlant, pCapacityTechFuel, pCapacityFuel, pCapacityTechFuelCountry, pCapacityFuelCountry, pCapacityPlantH2,
      pRetirementsPlant, pRetirementsFuel, pRetirementsCountry, pRetirementsFuelCountry,
      pNewCapacityFuel, pNewCapacityTech, pNewCapacityTechFuel, pNewCapacityFuelCountry, pNewCapacityTechCountry, pNewCapacityTechFuelCountry,
      pTransmissionCapacity, pNewTransmissionCapacity, pNewTransmissionCapacityExt, pAdditionalTransmissionCapacityExt,
      pCapacitySummary, pCapacitySummaryCountry,
* 2. COSTS
      pCostsPlant,
      pCapexInvestment, pCapexInvestmentPlant, pCapexInvestmentTransmission, pCapexInvestmentTransmissionExt, pCapexInvestmentComponent,
      pHourlyPrice, pImportCostsInternal, pExportRevenuesInternal, pCongestionRevenues, pTradeSharedBenefits,
      pCosts, pDiscountedWeightedCosts, pCostsCountry, pNetPresentCost, pNetPresentCostSystem, pNetPresentCostSystemPerMWh, pCostsSystem,
      pFuelCosts, pFuelCostsCountry, pFuelConsumption, pFuelConsumptionCountry,
* 3. ENERGY BALANCE
      pEnergyPlant, pEnergyTechFuel, pEnergyTechFuelComplete, pEnergyFuel, pEnergyFuelComplete, pEnergyTechFuelCountry, pEnergyFuelCountry,
      pUtilizationPlant, pUtilizationTech, pUtilizationFuel, pUtilizationTechFuel, pUtilizationFuelCountry, pUtilizationTechFuelCountry,
      pEnergyBalance, pEnergyBalanceCountry, pEnergyBalanceH2, pEnergyBalanceCountryH2,
* 4. ENERGY DISPATCH
      pDispatchPlant, pDispatchFuel, pDispatchTechFuel, pDispatch,
* 5. RESERVES
      pReserveSpinningPlantZone, pReserveSpinningFuelZone, pReserveSpinningTechFuelZone, pReserveSpinningPlantCountry, pReserveSpinningTechFuelCountry,
      pReserveMargin, pReserveMarginCountry,
* 6. INTERCONNECTIONS
      pInterchange, pInterconUtilization, pLossesTransmission, pInterchangeCountry, pLossesTransmissionCountry,
      pCongestionShare,
      pHourlyInterchangeExternal, pYearlyInterchangeExternal, pYearlyInterchangeExternalCountry, pHourlyInterchangeExternalCountry,
      pHourlyFlow, pHourlyFlowExternal,
      pInterchangeExternalExports, pInterchangeExternalImports, pInterconUtilizationExternalExports, pInterconUtilizationExternalImports,
      pNetImport,
      pExtTransferLimit, pTradePrice, pTradePriceExport, pCBAMLevy, pCBAMLevyExt, pCBAMLevyPaid,
* 7. EMISSIONS
      pEmissionsZone, pEmissionsIntensityZone, pEmissionsCountrySummary, pEmissionsIntensityCountry,
      pEmissionMarginalCosts, pEmissionMarginalCostsCountry,
* 8. PRICES
      pPrice, pPriceExport, pPriceImport, pPriceHub,
      pPriceCountry, pPriceExportCountry, pPriceImportCountry,
* 9. SPECIAL TECHNOLOGIES
      pCSPBalance, pCSPComponents, pPVwSTOBalance, pPVwSTOComponents, pStorageBalance, pStorageComponents,
      pSolarPower, pSolarEnergyZone, pSolarValueZone, pSolarCost,
* 10. METRICS
      pPlantAnnualLCOE, pNetPresentCostPerMWh,
      pGenCostsPerMWh,
      pCostsPerMWh, pCostsCountryPerMWh, pCostsSystemPerMWh,
      pDiscountedDemandZoneMWh, pDiscountedDemandCountryMWh, pDiscountedDemandSystemMWh,
* 11. SOLVER PARAMETERS
      pSolverParameters,
* 12. ADDITIONAL OUTPUTS
      pVarCost, pCapacityCredit,
* 13. YEAR WEIGHTS AND DISCOUNT FACTORS
      pWeightYear, pRR
;
$endIf.reportshort

* ---------------------------------------------------------
* Post-process CSV files: rename columns, fill TechFuel combinations, and calculate cumulative values
* Note: These treatments are for Tableau compatibility - warnings here are non-fatal
* ---------------------------------------------------------
embeddedCode Python:
from output_treatment import run_output_treatment_gams

output_dir = r"%OUTPUT_DIR%"
run_output_treatment_gams(gams, output_dir)

endEmbeddedCode
