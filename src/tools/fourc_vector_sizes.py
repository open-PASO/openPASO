"""WHICH LIST OF A 4C INPUT TAKES ITS LENGTH FROM ANOTHER PARAMETER, as 4C's own source states it: written by
scripts/fourc_vector_sizes_scanner.py from the 4C source tree of commit
89519cfe76251fc668617c4ab1a70b94fd86ec52, and checked against that tree by
tests/test_a_4c_list_whose_length_its_count_states_otherwise_is_named.py. Edit the scanner, not this file.

SIZED_BY   {group: {list name: {the name of an integer parameter of the same container that states its length:
           where 4C states it}}}: the group is the input group the list is read in (a material's name for the
           materials), "" where 4C states it in no named group (a condition's components; there one list name may take
           its length from another count in another container). `4C -p` prints a list's size only where it is a fixed
           number; 4C stops a deck whose list holds another number of entries than its count states ("Failed to match
           specification").
"""

SIZED_BY = {
    '': {
        'COUPLEDDOF_PORO': {
            'NUMDOF': 'src/art_net/4C_art_net_input.cpp:202',
        },
        'COUPLEDDOF_REDUCED': {
            'NUMDOF': 'src/art_net/4C_art_net_input.cpp:199',
        },
        'DISPLOFFSET': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:638',
        },
        'FUNCT': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validconditions.cpp:146',
        },
        'FUNCTNONLINSTIFF': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:642',
        },
        'ONOFF': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validconditions.cpp:142',
            'NUMMODES': 'src/global_legacy_module/4C_global_legacy_module_validconditions.cpp:814',
            'NUMSCAL': 'src/inpar/4C_inpar_scatra.cpp:537',
        },
        'PERMEABILITIES': {
            'NUMSCAL': 'src/inpar/4C_inpar_s2i.cpp:186',
        },
        'STIFF': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:630',
        },
        'STOICH': {
            'NUMSCAL': 'src/elch/4C_elch_input.cpp:360',
        },
        'STOICHIOMETRIES': {
            'NUMSCAL': 'src/inpar/4C_inpar_s2i.cpp:204',
        },
        'TIMEFUNCTDISPLOFFSET': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:640',
        },
        'TIMEFUNCTSTIFF': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:632',
        },
        'TIMEFUNCTVISCO': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:636',
        },
        'TIMES': {
            'NUMPOINTS': 'src/core/utils/src/functions/4C_utils_function_manager.cpp:80',
        },
        'VAL': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validconditions.cpp:144',
        },
        'VALUES': {
            'NUMPOINTS': 'src/core/utils/src/functions/4C_utils_function_manager.cpp:104',
        },
        'VISCO': {
            'NUMDOF': 'src/inpar/4C_inpar_structure.cpp:634',
        },
    },
    'ELAST_RemodelFiber': {
        'COLMASSFRAC': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2034',
        },
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2028',
        },
    },
    'FASTPOLYNOMIAL': {
        'COEFF': {
            'NUMCOEFF': 'src/core/utils/src/functions/4C_utils_function_library.cpp:70',
        },
    },
    'MAT_ConstraintMixture': {
        'HOMSTR': {
            'NUMHOM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2887',
        },
        'PRECOLL': {
            'NUMHOM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2873',
        },
    },
    'MAT_ElastHyper': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1578',
        },
    },
    'MAT_FluidPoroMultiPhase': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3131',
        },
    },
    'MAT_FluidPoroMultiPhaseReactions': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3150',
        },
        'REACIDS': {
            'NUMREAC': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3155',
        },
    },
    'MAT_FluidPoroSinglePhaseDofDiffPressure': {
        'PRESCOEFF': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3271',
        },
    },
    'MAT_FluidPoroSingleReaction': {
        'SCALE': {
            'TOTALNUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3177',
        },
    },
    'MAT_FluidPoroSingleVolFrac': {
        'SCALARDIFFS': {
            'NUMSCAL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3213',
        },
    },
    'MAT_GrowthRemodel_ElastHyper': {
        'MATIDSEL2D': {
            'NUMMATEL2D': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2594',
        },
        'MATIDSEL3D': {
            'NUMMATEL3D': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2590',
        },
        'MATIDSRF': {
            'NUMMATRF': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2586',
        },
    },
    'MAT_InelasticDefgradLinScalarAniso': {
        'GrowthDirection': {
            'NUMSPACEDIM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2697',
        },
    },
    'MAT_InelasticDefgradPolyIntercalFracAniso': {
        'GrowthDirection': {
            'NUMSPACEDIM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2743',
        },
        'POLY_PARAMS': {
            'POLY_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2747',
        },
    },
    'MAT_InelasticDefgradPolyIntercalFracIso': {
        'POLY_PARAMS': {
            'POLY_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2717',
        },
    },
    'MAT_LinElast1DGrowth': {
        'POLY_PARAMS': {
            'POLY_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4470',
        },
    },
    'MAT_Membrane_ElastHyper': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2544',
        },
    },
    'MAT_MultiplicativeSplitDefgradElastHyper': {
        'INELDEFGRADFACIDS': {
            'NUMFACINEL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2649',
        },
        'MATIDSEL': {
            'NUMMATEL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2643',
        },
    },
    'MAT_Muscle_Giantesio': {
        'ACTTIMES': {
            'ACTTIMESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:614',
        },
        'ACTVALUES': {
            'ACTINTERVALSNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:619',
        },
        'FRACACTMU': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:577',
        },
        'FTWITCH': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:581',
        },
        'INTERSTIM': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:573',
        },
        'TTWITCH': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:585',
        },
    },
    'MAT_Muscle_Weickenmeier': {
        'ACTTIMES': {
            'ACTTIMESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:489',
        },
        'ACTVALUES': {
            'ACTINTERVALSNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:494',
        },
        'FRACACTMU': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:452',
        },
        'FTWITCH': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:456',
        },
        'INTERSTIM': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:448',
        },
        'TTWITCH': {
            'MUTYPESNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:460',
        },
    },
    'MAT_PhaseLawByFunction': {
        'PRESCOEFF': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3353',
        },
    },
    'MAT_PhaseLawLinear': {
        'PRESCOEFF': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3310',
        },
    },
    'MAT_PhaseLawTangent': {
        'PRESCOEFF': {
            'NUMDOF': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3328',
        },
    },
    'MAT_PlasticElastHyper': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1609',
        },
    },
    'MAT_PlasticElastHyperVCU': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1684',
        },
    },
    'MAT_Struct_Damage': {
        'EPSBAR_P': {
            'SAMPLENUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1482',
        },
        'SIGMA_Y': {
            'SAMPLENUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1480',
        },
    },
    'MAT_Struct_Robinson': {
        'BETA': {
            'BETANUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1462',
        },
        'SHRTHRSHLD': {
            'SHRTHRSHLDNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1453',
        },
        'YOUNG': {
            'YOUNGNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1442',
        },
    },
    'MAT_Struct_ThermoPlasticLinElast': {
        'EPSBAR_P': {
            'SAMPLENUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1224',
        },
        'SIGMA_Y': {
            'SAMPLENUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1220',
        },
    },
    'MAT_Struct_ThermoStVenantK': {
        'YOUNG': {
            'YOUNGNUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1168',
        },
    },
    'MAT_ViscoElastHyper': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1593',
        },
    },
    'MAT_crystal_plasticity': {
        'DISDENSINIT': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4366',
        },
        'DISDYNRECCOEFF': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4374',
        },
        'DISGENCOEFF': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4370',
        },
        'GAMMADOTSLIPREF': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4362',
        },
        'GAMMADOTTWINREF': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4411',
        },
        'MFPSLIP': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4382',
        },
        'MFPTWIN': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4421',
        },
        'SLIPBYTWIN': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4391',
        },
        'SLIPHPCOEFF': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4386',
        },
        'SLIPRATEEXP': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4358',
        },
        'SLIPSETMEMBERS': {
            'NUMSLIPSYS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4354',
        },
        'TAUT0': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4416',
        },
        'TAUY0': {
            'NUMSLIPSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4378',
        },
        'TWINBYSLIP': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4433',
        },
        'TWINBYTWIN': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4438',
        },
        'TWINHPCOEFF': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4427',
        },
        'TWINRATEEXP': {
            'NUMTWINSETS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4406',
        },
        'TWINSETMEMBERS': {
            'NUMTWINSYS': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4401',
        },
    },
    'MAT_elchmat': {
        'PHASEIDS': {
            'NUMPHASE': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1098',
        },
    },
    'MAT_elchphase': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1116',
        },
    },
    'MAT_electrode': {
        'COND_PARA': {
            'COND_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:940',
        },
        'COND_TEMP_SCALE_FUNCT_PARA': {
            'COND_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:947',
        },
        'DIFF_COEF_TEMP_SCALE_FUNCT_PARA': {
            'DIFF_COEF_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:932',
        },
        'DIFF_PARA': {
            'DIFF_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:924',
        },
    },
    'MAT_matlist': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1017',
        },
    },
    'MAT_matlist_chemo_reac': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1071',
        },
        'PAIRIDS': {
            'NUMPAIR': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1074',
        },
        'REACIDS': {
            'NUMREAC': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1078',
        },
    },
    'MAT_matlist_chemotaxis': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1051',
        },
        'PAIRIDS': {
            'NUMPAIR': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1054',
        },
    },
    'MAT_matlist_reactions': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1032',
        },
        'REACIDS': {
            'NUMREAC': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:1035',
        },
    },
    'MAT_newman': {
        'COND_PARA': {
            'COND_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:742',
        },
        'COND_TEMP_SCALE_FUNCT_PARA': {
            'COND_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:749',
        },
        'DIFF_COEF_TEMP_SCALE_FUNCT_PARA': {
            'DIFF_COEF_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:721',
        },
        'DIFF_PARA': {
            'DIFF_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:713',
        },
        'THERM_PARA': {
            'THERM_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:736',
        },
        'TRANS_PARA': {
            'TRANS_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:729',
        },
    },
    'MAT_newman_multiscale': {
        'COND_PARA': {
            'COND_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:818',
        },
        'COND_TEMP_SCALE_FUNCT_PARA': {
            'COND_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:825',
        },
        'DIFF_COEF_TEMP_SCALE_FUNCT_PARA': {
            'DIFF_COEF_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:797',
        },
        'DIFF_PARA': {
            'DIFF_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:789',
        },
        'THERM_PARA': {
            'THERM_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:812',
        },
        'TRANS_PARA': {
            'TRANS_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:805',
        },
    },
    'MAT_scatra_chemotaxis': {
        'PAIR': {
            'NUMSCAL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:377',
        },
    },
    'MAT_scatra_multiporo_temperature': {
        'CP_FLUID': {
            'NUMFLUIDPHASES_IN_MULTIPHASEPORESPACE': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:342',
        },
        'CP_VOLFRAC': {
            'NUMVOLFRAC': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:346',
        },
        'KAPPA_FLUID': {
            'NUMFLUIDPHASES_IN_MULTIPHASEPORESPACE': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:350',
        },
        'KAPPA_VOLFRAC': {
            'NUMVOLFRAC': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:353',
        },
    },
    'MAT_scatra_reaction': {
        'ROLE': {
            'NUMSCAL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:250',
        },
        'STOICH': {
            'NUMSCAL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:240',
        },
    },
    'MAT_scatra_reaction_poro': {
        'ROLE': {
            'NUMSCAL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:225',
        },
        'STOICH': {
            'NUMSCAL': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:214',
        },
    },
    'MAT_scl': {
        'COND_PARA': {
            'COND_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:875',
        },
        'COND_TEMP_SCALE_FUNCT_PARA': {
            'COND_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:882',
        },
        'DIFF_COEF_TEMP_SCALE_FUNCT_PARA': {
            'DIFF_COEF_TEMP_SCALE_FUNCT_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:861',
        },
        'DIFF_PARA': {
            'DIFF_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:853',
        },
        'TRANS_PARA': {
            'TRANS_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:869',
        },
    },
    'MIX_Constituent_ElastHyper': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3953',
        },
    },
    'MIX_Constituent_ElastHyper_Damage': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3971',
        },
    },
    'MIX_Constituent_ElastHyper_ElastinMembrane': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:3996',
        },
        'MEMBRANEMATIDS': {
            'MEMBRANENUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:4000',
        },
    },
    'Redlich-Kister': {
        'OCP_PARA': {
            'OCP_PARA_NUM': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:982',
        },
    },
    'VISCO_BRANCH': {
        'MATIDS': {
            'NUMMAT': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2462',
        },
    },
    'VISCO_GeneralizedGenMax': {
        'MATIDS': {
            'NUMBRANCH': 'src/global_legacy_module/4C_global_legacy_module_validmaterials.cpp:2446',
        },
    },
}
