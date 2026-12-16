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
* - The model requires input data in .GDX.
*
* Contact:
* Claire Nicolas, cnicolas@worldbank.org
**********************************************************************


$if not set TRACE $set TRACE 0

* Shared resources folder (headers and lookup tables - constant across all input folders)
* Use modeldir (set in main.gms) to ensure correct path regardless of working directory
$if not set FOLDER_RESOURCES $set FOLDER_RESOURCES "%modeldir%resources"

* Define by default path
* SETTINGS
$if not set pSettings $set pSettings %FOLDER_INPUT%/pSettings.csv
$if not set zcmap $set zcmap %FOLDER_INPUT%/zcmap.csv
$if not set y $set y %FOLDER_INPUT%/y.csv
$if not set pHours $set pHours %FOLDER_INPUT%/pHours.csv
$if not set pDays $set pDays %FOLDER_RESOURCES%/dispatch/dispatch_month_days.csv
$if not set mapTS $set mapTS %FOLDER_RESOURCES%/dispatch/dispatch_map_ts.csv

* LOAD DATA
$if not set pDemandForecast $set pDemandForecast %FOLDER_INPUT%/load/pDemandForecast_sapp_adapted_v2_mozalout.csv
$if not set pDemandProfile $set pDemandProfile %FOLDER_INPUT%/load/pDemandProfile.csv
$if not set pDemandData $set pDemandData %FOLDER_INPUT%/load/pDemandData.csv
$if not set sRelevant $set sRelevant %FOLDER_INPUT%/load/sRelevant.csv
$if not set pEnergyEfficiencyFactor $set pEnergyEfficiencyFactor %FOLDER_INPUT%/load/pEnergyEfficiencyFactor.csv

* SUPPLY DATA
$if not set pGenDataInput $set pGenDataInput %FOLDER_INPUT%/supply/pGenDataInput_SAPP_v3_Zim.csv
$if not set pGenDataInputDefault $set pGenDataInputDefault %FOLDER_INPUT%/supply/pGenDataInputDefault.csv
$if not set pAvailability $set pAvailability %FOLDER_INPUT%/supply/pAvailabilityCustom.csv
$if not set pAvailabilityDefault $set pAvailabilityDefault %FOLDER_INPUT%/supply/pAvailabilityDefault.csv
$if not set pEvolutionAvailability $set pEvolutionAvailability %FOLDER_INPUT%/supply/pEvolutionAvailability.csv
$if not set pVREgenProfile $set pVREgenProfile %FOLDER_INPUT%/supply/pVREgenProfile.csv
$if not set pVREProfile $set pVREProfile %FOLDER_INPUT%/supply/pVREProfile.csv
$if not set pCapexTrajectories $set pCapexTrajectories %FOLDER_INPUT%/supply/pCapexTrajectoriesCustom.csv
$if not set pCapexTrajectoriesDefault $set pCapexTrajectoriesDefault %FOLDER_INPUT%/supply/pCapexTrajectoriesDefault.csv
$if not set pFuelPrice $set pFuelPrice %FOLDER_INPUT%/supply/pFuelPrice.csv

* OTHER SUPPLY OPTIONS
$if not set pCSPData $set pCSPData %FOLDER_INPUT%/supply/pCSPData.csv
$if not set pStorageDataInput $set pStorageDataInput %FOLDER_INPUT%/supply/pStorageDataInput.csv
$if not set pStorageDataInputDefault $set pStorageDataInputDefault %FOLDER_INPUT%/supply/pStorageDataInputDefault.csv

* RESOURCES (shared across all input folders)
$if not set pSettingsHeader $set pSettingsHeader %FOLDER_RESOURCES%/headers/pSettingsHeader.csv
$if not set pGenDataInputHeader $set pGenDataInputHeader %FOLDER_RESOURCES%/headers/pGenDataInputHeader.csv
$if not set pStorageDataHeader $set pStorageDataHeader %FOLDER_RESOURCES%/headers/pStorageDataHeader.csv
$if not set pH2Header $set pH2Header %FOLDER_RESOURCES%/headers/pH2Header.csv

$if not set pTechFuel $set pTechFuel %FOLDER_RESOURCES%/pTechFuel.csv
$if not set pFuelCarbonContent $set pFuelCarbonContent %FOLDER_RESOURCES%/pFuelCarbonContent.csv

* GENERIC DEFAULTS (tech-fuel level, applied when zone-specific defaults are missing)
$if not set pGenDataInputGeneric $set pGenDataInputGeneric %FOLDER_RESOURCES%/pGenDataInputGeneric.csv
$if not set pAvailabilityGeneric $set pAvailabilityGeneric %FOLDER_RESOURCES%/pAvailabilityGeneric.csv
$if not set pCapexTrajectoriesGeneric $set pCapexTrajectoriesGeneric %FOLDER_RESOURCES%/pCapexTrajectoriesGeneric.csv
$if not set pStorageDataInputGeneric $set pStorageDataInputGeneric %FOLDER_RESOURCES%/pStorageDataInputGeneric.csv

* RESERVE
$if not set pPlanningReserveMargin $set pPlanningReserveMargin %FOLDER_INPUT%/reserve/pPlanningReserveMargin.csv
$if not set pSpinningReserveReqCountry $set pSpinningReserveReqCountry %FOLDER_INPUT%/reserve/pSpinningReserveReqCountry.csv
$if not set pSpinningReserveReqSystem $set pSpinningReserveReqSystem %FOLDER_INPUT%/reserve/pSpinningReserveReqSystem.csv

* TRADE
$if not set zext $set zext %FOLDER_INPUT%/trade/zext.csv
$if not set pTransmissionHeader $set pTransmissionHeader %FOLDER_RESOURCES%/headers/pTransmissionHeader.csv
$if not set pExtTransferLimit $set pExtTransferLimit %FOLDER_INPUT%/trade/pExtTransferLimit.csv
$if not set pLossFactorInternal $set pLossFactorInternal %FOLDER_INPUT%/trade/pLossFactorInternal.csv
$if not set pMaxAnnualExternalTradeShare $set pMaxAnnualExternalTradeShare %FOLDER_INPUT%/trade/pMaxAnnualExternalTradeShare.csv
$if not set pMaxAnnualInternalTradeShare $set pMaxAnnualInternalTradeShare %FOLDER_INPUT%/trade/pMaxAnnualInternalTradeShare.csv
$if not set pMinImport $set pMinImport %FOLDER_INPUT%/trade/pMinImport_mozalout.csv
$if not set pContractedTradeFlag $set pContractedTradeFlag %FOLDER_INPUT%/trade/pContractedTradeFlag.csv
$if not set pContractedTradeEnergy $set pContractedTradeEnergy %FOLDER_INPUT%/trade/pContractedTradeEnergy.csv
$if not set pNewTransmission $set pNewTransmission %FOLDER_INPUT%/trade/pNewTransmission.csv
$if not set pTradePrice $set pTradePrice %FOLDER_INPUT%/trade/pTradePrice.csv
$if not set pTransferLimit $set pTransferLimit %FOLDER_INPUT%/trade/pTransferLimit.csv
$if not set pTransferOutage $set pTransferOutage %FOLDER_INPUT%/trade/pTransferOutage.csv
$if not set pMaxAnnualImportCountry $set pMaxAnnualImportCountry %FOLDER_INPUT%/trade/pMaxAnnualImportCountry.csv
$if not set pGenOutage $set pGenOutage %FOLDER_INPUT%/supply/pGenOutage.csv
$if not set pExtTradeEnergy $set pExtTradeEnergy %FOLDER_INPUT%/trade/pExtTradeEnergy.csv

* CONSTRAINT
$if not set pCarbonPrice $set pCarbonPrice %FOLDER_INPUT%/constraint/pCarbonPrice.csv
$if not set pEmissionsCountry $set pEmissionsCountry %FOLDER_INPUT%/constraint/pEmissionsCountry.csv
$if not set pEmissionsTotal $set pEmissionsTotal %FOLDER_INPUT%/constraint/pEmissionsTotal.csv
$if not set pMaxFuellimit $set pMaxFuellimit %FOLDER_INPUT%/constraint/pMaxFuellimit.csv
$if not set pMaxGenerationByFuel $set pMaxGenerationByFuel %FOLDER_INPUT%/constraint/pMaxGenerationByFuel.csv
$if not set pMinGenByFuel $set pMinGenByFuel %FOLDER_INPUT%/constraint/pMinGenerationByFuel.csv
$if not set pMaxShareGenerationByTech $set pMaxShareGenerationByTech %FOLDER_INPUT%/constraint/pMaxShareGenerationByTech.csv
$if not set pCountryBuildLimitY $set pCountryBuildLimitY %FOLDER_INPUT%/constraint/pCountryBuildLimitYear.csv

* OPTIONAL INPUTS: when the file is missing, read a header-only placeholder so the constraint is inactive
$ifThen not exist "%pMaxAnnualInternalTradeShare%"
$log pMaxAnnualInternalTradeShare not found (%pMaxAnnualInternalTradeShare%): constraint inactive
$set pMaxAnnualInternalTradeShare %FOLDER_RESOURCES%/optional_empty/pMaxAnnualInternalTradeShare.csv
$endIf
$ifThen not exist "%pMaxShareGenerationByTech%"
$log pMaxShareGenerationByTech not found (%pMaxShareGenerationByTech%): constraint inactive
$set pMaxShareGenerationByTech %FOLDER_RESOURCES%/optional_empty/pMaxShareGenerationByTech.csv
$endIf
$ifThen not exist "%pMinGenByFuel%"
$log pMinGenByFuel not found (%pMinGenByFuel%): constraint inactive
$set pMinGenByFuel %FOLDER_RESOURCES%/optional_empty/pMinGenerationByFuel.csv
$endIf
$ifThen not exist "%pCountryBuildLimitY%"
$log pCountryBuildLimitY not found (%pCountryBuildLimitY%): constraint inactive
$set pCountryBuildLimitY %FOLDER_RESOURCES%/optional_empty/pCountryBuildLimitYear.csv
$endIf
$ifThen not exist "%pContractedTradeFlag%"
$log pContractedTradeFlag not found (%pContractedTradeFlag%): constraint inactive
$set pContractedTradeFlag %FOLDER_RESOURCES%/optional_empty/pContractedTradeFlag.csv
$endIf
$ifThen not exist "%pContractedTradeEnergy%"
$log pContractedTradeEnergy not found (%pContractedTradeEnergy%): constraint inactive
$set pContractedTradeEnergy %FOLDER_RESOURCES%/optional_empty/pContractedTradeEnergy.csv
$endIf
$ifThen not exist "%pTransferOutage%"
$log pTransferOutage not found (%pTransferOutage%): no transfer capacity outage
$set pTransferOutage %FOLDER_RESOURCES%/optional_empty/pTransferOutage.csv
$endIf
$ifThen not exist "%pMaxAnnualImportCountry%"
$log pMaxAnnualImportCountry not found (%pMaxAnnualImportCountry%): constraint inactive
$set pMaxAnnualImportCountry %FOLDER_RESOURCES%/optional_empty/pMaxAnnualImportCountry.csv
$endIf
$ifThen not exist "%pGenOutage%"
$log pGenOutage not found (%pGenOutage%): no generator outage
$set pGenOutage %FOLDER_RESOURCES%/optional_empty/pGenOutage.csv
$endIf
$ifThen not exist "%pExtTradeEnergy%"
$log pExtTradeEnergy not found (%pExtTradeEnergy%): no border volume cap
$set pExtTradeEnergy %FOLDER_RESOURCES%/optional_empty/pExtTradeEnergy.csv
$endIf

* H2 RELATED
$if not set pH2DataExcel $set pH2DataExcel %FOLDER_INPUT%/h2/pH2DataExcel.csv
$if not set pAvailabilityH2 $set pAvailabilityH2 %FOLDER_INPUT%/h2/pAvailabilityH2.csv
$if not set pFuelDataH2 $set pFuelDataH2 %FOLDER_INPUT%/h2/pFuelDataH2.csv
$if not set pCapexTrajectoryH2 $set pCapexTrajectoryH2 %FOLDER_INPUT%/h2/pCapexTrajectoryH2.csv
$if not set pH2DataExcel $set pH2DataExcel %FOLDER_INPUT%/h2/pH2DataExcel.csv
$if not set pExternalH2 $set pExternalH2 %FOLDER_INPUT%/h2/pExternalH2.csv


$log ### reading using Connect and CSV Input with Python

$onEmbeddedCode Connect:


- CSVReader:
    trace: %TRACE%
    file: %pSettingsHeader%
    name: pSettingsHeader
    indexColumns: [1]
    type: set


- CSVReader:
    trace: %TRACE%
    file: %pSettings%
    name: pSettings
    indexColumns: [2]
    valueColumns: [3]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pDays%
    name: pDays
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1]
    valueColumns: [2]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pGenDataInputHeader%
    name: pGenDataInputHeader
    indexColumns: [1]
    type: set
    
- CSVReader:
    trace: %TRACE%
    file: %pStorageDataHeader%
    name: pStorageDataHeader
    indexColumns: [1]
    type: set
    
- CSVReader:
    trace: %TRACE%
    file: %pH2Header%
    name: pH2Header
    indexColumns: [1]
    type: set


- CSVReader:
    trace: %TRACE%
    file: %zcmap%
    name: zcmap
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2]
    type: set

- CSVReader:
    trace: %TRACE%
    file: %mapTS%
    name: mapTS
    indexSubstitutions: {.nan: ""}
    indexColumns: [1, 2, 3, 4]
    type: set

- CSVReader:
    trace: %TRACE%
    file: %y%
    name: y
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    type: set
    

- CSVReader:
    trace: %TRACE%
    file: %pHours%
    name: pHours
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    header: [1]
    indexColumns: [1, 2]
    type: par


# LOAD DATA

- CSVReader:
    trace: %TRACE%
    file: %pDemandForecast%
    name: pDemandForecast
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pDemandProfile%
    name: pDemandProfile
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par
    
- CSVReader:
    trace: %TRACE%
    file: %pDemandData%
    name: pDemandData
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2, 3, 4]
    header: [1]
    type: par
    
- CSVReader:
    trace: %TRACE%
    file: %sRelevant%
    name: sRelevant
    indexColumns: [1]
    type: set


- CSVReader:
    trace: %TRACE%
    file: %pEnergyEfficiencyFactor%
    name: pEnergyEfficiencyFactor
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    header: [1]
    indexColumns: [1]
    type: par


# SUPPLY DATA


- CSVReader:
    trace: %TRACE%
    file: %pTechFuel%
    name: pTechFuel
    indexSubstitutions: {.nan: ""}
    header: [1]
    indexColumns: [1, 2]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pGenDataInput%
    name: gmap
    indexSubstitutions: {.nan: ""}
    indexColumns: [1,2,3,4]
    type: set

- CSVReader:
    trace: %TRACE%
    file: %pGenDataInput%
    name: pGenDataInput
    indexColumns: [1,2,3,4]
    valueSubstitutions: {0: EPS}
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pGenDataInputDefault%
    name: pGenDataInputDefault
    indexColumns: [1,2,3]
    valueSubstitutions: {0: EPS}
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pGenDataInputGeneric%
    name: pGenDataInputGeneric
    indexColumns: [1,2]
    valueSubstitutions: {0: EPS}
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pAvailability%
    name: pAvailabilityInput
    valueSubstitutions: {0: EPS}
    indexColumns: [1]
    header: [1]
    type: par
    
- CSVReader:
    trace: %TRACE%
    file: %pAvailabilityDefault%
    name: pAvailabilityDefault
    indexColumns: [1, 2, 3]
    valueSubstitutions: {0: EPS}
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pAvailabilityGeneric%
    name: pAvailabilityGeneric
    indexColumns: [1, 2]
    valueColumns: [3]
    valueSubstitutions: {0: EPS}
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pEvolutionAvailability%
    name: pEvolutionAvailability
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pVREgenProfile%
    name: pVREgenProfile
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pVREProfile%
    name: pVREProfile
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2, 3, 4]
    header: [1]
    type: par


- CSVReader:
    trace: %TRACE%
    file: %pCapexTrajectories%
    name: pCapexTrajectories
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pCapexTrajectoriesDefault%
    name: pCapexTrajectoriesDefault
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pCapexTrajectoriesGeneric%
    name: pCapexTrajectoriesGeneric
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2]
    header: [1]
    type: par
    
- CSVReader:
    file: %pFuelPrice%
    name: pFuelPrice
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    header: [1]
    indexColumns: [1, 2]
    type: par
    
# OTHER SUPLLY OPTIONS

- CSVReader:
    trace: %TRACE%
    file: %pCSPData%
    name: pCSPData
    indexSubstitutions: {.nan: "", .nan: EPS}
    indexColumns: [1, 2]
    header: [1]
    type: par

# Column 5 ("Linked plant") holds generator names, so it is read separately as a set
# and skipped here: numeric values start at column 6.
- CSVReader:
    trace: %TRACE%
    file: %pStorageDataInput%
    name: pStorageDataInput
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1,2,3,4]
    valueColumns: "6:lastCol"
    header: true
    stack: true
    type: par

# Storage unit (column 1) linked to plant (column 5); rows with an empty "Linked plant" are dropped
- CSVReader:
    trace: %TRACE%
    file: %pStorageDataInput%
    name: sStorageLinkedPlant
    indexColumns: [1,5]
    type: set

- CSVReader:
    trace: %TRACE%
    file: %pStorageDataInputDefault%
    name: pStorageDataInputDefault
    indexColumns: [1,2,3]
    valueSubstitutions: {0: EPS}
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pStorageDataInputGeneric%
    name: pStorageDataInputGeneric
    indexColumns: [1,2]
    valueSubstitutions: {0: EPS}
    header: [1]
    type: par

# RESOURCES

- CSVReader:
    trace: %TRACE%
    file: %pFuelCarbonContent%
    name: pFuelCarbonContent
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    valueColumns: [2]
    type: par

# RESERVE

- CSVReader:
    trace: %TRACE%
    file: %pPlanningReserveMargin%
    name: pPlanningReserveMargin
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    valueColumns: [2]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pSpinningReserveReqCountry%
    name: pSpinningReserveReqCountry
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pSpinningReserveReqSystem%
    name: pSpinningReserveReqSystem
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    valueColumns: [2]
    type: par


# TRADE

- CSVReader:
    trace: %TRACE%
    file: %zext%
    name: zext
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    type: set

- CSVReader:
    trace: %TRACE%
    file: %pTransmissionHeader%
    name: pTransmissionHeader
    indexColumns: [1]
    type: set

- CSVReader:
    trace: %TRACE%
    file: %pExtTransferLimit%
    name: pExtTransferLimit
    valueSubstitutions: {0: .nan}
    indexColumns: [1,2,3,4]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pMaxAnnualExternalTradeShare%
    name: pMaxAnnualExternalTradeShare
    indexColumns: [1]
    header: [1]
    type: par
    
- CSVReader:
    trace: %TRACE%
    file: %pMaxAnnualInternalTradeShare%
    name: pMaxAnnualInternalTradeShare
    indexColumns: [1]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pTradePrice%
    name: pTradePrice
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2, 3, 4]
    header: [1]
    type: par

# Each row of pNewTransmission is a transmission stage, labelled by its row (r1, r2, ...),
# so a corridor can be listed several times (e.g. one line in 2028, a second in 2030).
- CSVReader:
    trace: %TRACE%
    file: %pNewTransmission%
    name: pNewTransmissionRaw
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2]
    valueColumns: "3:lastCol"
    header: true
    stack: true
    autoRow: r
    type: par

# Staged version (z,z2,stage,header)
- Projection:
    name: pNewTransmissionRaw(r,z,z2,h)
    newName: pNewTransmissionStage(z,z2,r,h)

# Corridor-level version (z,z2,header) for entry files without stages: first row per corridor
- Projection:
    name: pNewTransmissionStage(z,z2,r,h)
    newName: pNewTransmission(z,z2,h)
    aggregationMethod: first

- CSVReader:
    trace: %TRACE%
    file: %pLossFactorInternal%
    name: pLossFactorInternal
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pTransferLimit%
    name: pTransferLimit
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par
    
# Share of internal transfer capacity unavailable (0-1) by corridor, season and year.
# Optional, used by the Monte Carlo interconnection outages; missing values = no outage.
- CSVReader:
    trace: %TRACE%
    file: %pTransferOutage%
    name: pTransferOutage
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par

# Maximum annual cross-border imports by country and year (GWh): imports from external
# zones plus flows from zones of other countries. Optional, used by the outage assessment.
# A blank cell means no cap; 0 means no imports allowed (kept as EPS).
- CSVReader:
    trace: %TRACE%
    file: %pMaxAnnualImportCountry%
    name: pMaxAnnualImportCountry
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1]
    header: [1]
    type: par

# Share of a generator unavailable (0-1) by year: 1 = no output, no spinning reserve and
# no capacity credit in that year. Optional, used by the outage assessment; missing = no outage.
- CSVReader:
    trace: %TRACE%
    file: %pGenOutage%
    name: pGenOutage
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par

# Seasonal trade volume cap per external border and direction (GWh): z, zext, q, type
# (Import/Export), one column per year. Optional, written by --focus_country from the
# regional run. A blank cell means no cap; 0 means no trade (kept as EPS).
- CSVReader:
    trace: %TRACE%
    file: %pExtTradeEnergy%
    name: pExtTradeEnergy
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS}
    indexColumns: [1,2,3,4]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pMinImport%
    name: pMinImport
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pContractedTradeFlag%
    name: pContractedTradeFlag
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2, 3]
    valueColumns: [4]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pContractedTradeEnergy%
    name: pContractedTradeEnergy
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par


# ENVIRONMENTAL CONSTRAINT

- CSVReader:
    trace: %TRACE%
    file: %pCarbonPrice%
    name: pCarbonPrice
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    valueColumns: [2]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pEmissionsCountry%
    name: pEmissionsCountry
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par
    

- CSVReader:
    trace: %TRACE%
    file: %pCountryBuildLimitY%
    name: pCountryBuildLimitY
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pEmissionsTotal%
    name: pEmissionsTotal
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    valueColumns: [2]
    type: par


- CSVReader:
    trace: %TRACE%
    file: %pMaxFuellimit%
    name: pMaxFuellimit
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1, 2]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pMaxGenerationByFuel%
    name: pMaxGenerationByFuel
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS,.nan: INF, "":INF}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pMaxShareGenerationByTech%
    name: pMaxShareGenerationByTech
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS,.nan: INF, "":INF}
    indexColumns: [1, 2]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pMinGenByFuel%
    name: pMinGenByFuel
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: EPS,.nan: 0, "":0}
    indexColumns: [1, 2, 3]
    header: [1]
    type: par

# H2 RELATED

- CSVReader:
    trace: %TRACE%
    file: %pH2DataExcel%
    name: pH2DataExcel
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par


- CSVReader:
    trace: %TRACE%
    file: %pAvailabilityH2%
    name: pAvailabilityH2
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pFuelDataH2%
    name: pFuelDataH2
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    valueColumns: [2]
    type: par

- CSVReader:
    trace: %TRACE%
    file: %pCapexTrajectoryH2%
    name: pCapexTrajectoryH2
    indexSubstitutions: {.nan: ""}
    valueSubstitutions: {0: .nan}
    indexColumns: [1]
    header: [1]
    type: par


- CSVReader:
    trace: %TRACE%
    file: %pExternalH2%
    name: pExternalH2
    indexColumns: [1, 2]
    header: [1]
    type: par

- GDXWriter:
    file: input.gdx
    symbols: all


$offEmbeddedCode