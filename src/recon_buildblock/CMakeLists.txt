# Copyright 2025 -  University Medical Center Groningen
# Copyright 2011-01-01 - 2011-06-30 Hammersmith Imanet Ltd
# Copyright 2011-07-01 - 2013 Kris Thielemans

# This file is part of STIR.
#
# SPDX-License-Identifier: Apache-2.0
#
# See STIR/LICENSE.txt for details

# cmake file for building STIR. See the STIR User's Guide and http://www.cmake.org.

set(dir recon_buildblock)

set (dir_LIB_SOURCES ${dir}_LIB_SOURCES)

set(${dir_LIB_SOURCES}
 ArtificialScanner3D.cxx
 missing_data/MissingDataReprojection3D.cxx
 ForwardProjectorByBin.cxx
	BackProjectorByBin.cxx
	ProjectorByBinPair.cxx
        find_basic_vs_nums_in_subset.cxx
	DataSymmetriesForBins.cxx
	SymmetryOperation.cxx
	TrivialDataSymmetriesForBins.cxx
)

if (STIR_WITH_Parallelproj_PROJECTOR)
  list(APPEND ${dir_LIB_SOURCES}
    Parallelproj_projector/ForwardProjectorByBinParallelproj.cxx
    Parallelproj_projector/BackProjectorByBinParallelproj.cxx
    Parallelproj_projector/ProjectorByBinPairUsingParallelproj.cxx
    Parallelproj_projector/ParallelprojHelper.cxx
  )
endif()

if (NOT MINI_STIR)
  list(APPEND ${dir_LIB_SOURCES}
	PresmoothingForwardProjectorByBin.cxx
	ForwardProjectorByBinUsingRayTracing.cxx
	ForwardProjectorByBinUsingRayTracing_Siddon.cxx
	BackProjectorByBinUsingInterpolation.cxx
	BackProjectorByBinUsingInterpolation_linear.cxx
	BackProjectorByBinUsingInterpolation_piecewise_linear.cxx
	PostsmoothingBackProjectorByBin.cxx
	Reconstruction.cxx
	AnalyticReconstruction.cxx
	IterativeReconstruction.cxx
	distributable.cxx
	DataSymmetriesForDensels.cxx
	DataSymmetriesForBins_PET_CartesianGrid.cxx
	SymmetryOperations_PET_CartesianGrid.cxx
	ProjMatrixElemsForOneBin.cxx
	ProjMatrixElemsForOneDensel.cxx
	ProjMatrixByBin.cxx
	ProjMatrixByBinUsingRayTracing.cxx
	ProjMatrixByBinUsingInterpolation.cxx
	ProjMatrixByBinFromFile.cxx
	ProjMatrixByBinSPECTUB.cxx
	SPECTUB_Tools.cxx
	SPECTUB_Weight3d.cxx
	ProjMatrixByBinPinholeSPECTUB.cxx
	PinholeSPECTUB_Tools.cxx
	PinholeSPECTUB_Weight3d.cxx
	ForwardProjectorByBinUsingProjMatrixByBin.cxx
	BackProjectorByBinUsingProjMatrixByBin.cxx
	BackProjectorByBinUsingSquareProjMatrixByBin.cxx
	RayTraceVoxelsOnCartesianGrid.cxx
	ProjectorByBinPairUsingProjMatrixByBin.cxx
	ProjectorByBinPairUsingSeparateProjectors.cxx
	BinNormalisation.cxx
	BinNormalisationWithCalibration.cxx
	ChainedBinNormalisation.cxx
	BinNormalisationFromProjData.cxx
	TrivialBinNormalisation.cxx
	BinNormalisationFromAttenuationImage.cxx
	BinNormalisationSPECT.cxx
        BinNormalisationPETFromComponents.cxx
        ML_estimate_component_based_normalisation.cxx
	GeneralisedPrior.cxx
	ProjDataRebinning.cxx
	FourierRebinning.cxx
	PLSPrior.cxx
        QuadraticPrior.cxx
        RelativeDifferencePrior.cxx

	LogcoshPrior.cxx
	FilterRootPrior.cxx
	GeneralisedObjectiveFunction.cxx
	PoissonLogLikelihoodWithLinearModelForMean.cxx
	PoissonLogLikelihoodWithLinearModelForMeanAndProjData.cxx
	PoissonLogLikelihoodWithLinearModelForMeanAndListModeData.cxx
	PoissonLogLikelihoodWithLinearModelForMeanAndListModeDataWithProjMatrixByBin.cxx
        PoissonLogLikelihoodWithLinearKineticModelAndDynamicProjectionData.cxx
        PoissonLogLikelihoodWithLinearModelForMeanAndGatedProjDataWithMotion.cxx
	SqrtHessianRowSum.cxx
    )

  if (HAVE_ECAT)
 list(APPEND ${dir_LIB_SOURCES}
	BinNormalisationFromECAT7.cxx
 )
endif()

# ECAT8 doesn't need the LLN matrix library
list(APPEND ${dir_LIB_SOURCES}
	BinNormalisationFromECAT8.cxx
)

if (HAVE_PETSIRD)
  list(APPEND ${dir_LIB_SOURCES}
	BinNormalisationFromPETSIRD.cxx
  )
endif()

if (HAVE_HDF5)
list(APPEND ${dir_LIB_SOURCES}
         BinNormalisationFromGEHDF5.cxx
 )
endif()

if(STIR_MPI)
set(${dir_LIB_SOURCES}
     ${${dir_LIB_SOURCES}}
	distributableMPICacheEnabled.cxx
	distributed_functions.cxx
	DistributedWorker.cxx
	DistributedCachingInformation.cxx
	distributed_test_functions.cxx
)
endif()

if (STIR_WITH_NiftyPET_PROJECTOR)
  list(APPEND ${dir_LIB_SOURCES}
    NiftyPET_projector/NiftyPETHelper.cxx
    NiftyPET_projector/ForwardProjectorByBinNiftyPET.cxx
    NiftyPET_projector/BackProjectorByBinNiftyPET.cxx
    NiftyPET_projector/ProjectorByBinPairUsingNiftyPET.cxx
  )
endif()

if (STIR_WITH_CUDA)
  list(APPEND ${dir_LIB_SOURCES}
		CUDA/CudaRelativeDifferencePrior.cu
		CUDA/CudaGibbsPenaltiesInstantiations.cu
		SPECTGPU_projector/BackProjectorByBinSPECTGPU.cxx
		SPECTGPU_projector/ForwardProjectorByBinSPECTGPU.cxx
                SPECTGPU_projector/ProjectorByBinPairUsingSPECTGPU.cxx
                SPECTGPU_projector/SPECTGPUForwardProjectorCUDA.cu
                SPECTGPU_projector/SPECTGPUBackwardProjectorCUDA.cu
                SPECTGPU_projector/SPECTGPUProjection.cu
                SPECTGPU_projector/SPECTGPURotateAndGaussianInterpolate.cu
                SPECTGPU_projector/SPECTGPUPSFGaussian.cu
                SPECTGPU_projector/AllocatedStack.cxx
  )
endif()

endif() # MINI_STIR

target_sources(${STIR_BUILDBLOCK_LIB} PRIVATE ${${dir_LIB_SOURCES}})

set(TARGET ${STIR_BUILDBLOCK_LIB})

if (STIR_MPI)
  target_include_directories(${TARGET} ${MPI_CXX_INCLUDE_PATH})
  target_link_libraries(${TARGET} PUBLIC ${MPI_CXX_LIBRARIES})
endif()

if (STIR_OPENMP)
  target_link_libraries(${TARGET} PUBLIC ${OpenMP_EXE_LINKER_FLAGS})
endif()

if (NOT MINI_STIR)
  # not necessary as all in one library now
  # target_link_libraries(${TARGET} PUBLIC ${STIR_SPATIAL_TRANSFORMATION_BUIDBLOCK_LIB} )

if (STIR_WITH_NiftyPET_PROJECTOR)
	target_link_libraries(${TARGET} PRIVATE NiftyPET::petprj)
	target_link_libraries(${TARGET} PRIVATE NiftyPET::mmr_auxe)
	target_link_libraries(${TARGET} PRIVATE NiftyPET::mmr_lmproc)
	target_link_libraries(${TARGET} PRIVATE CUDA::cudart)
endif()

endif()

if (STIR_WITH_Parallelproj_PROJECTOR)
  if (PARALLELPROJ_VERSION VERSION_LESS 2.0)
    # variable to enable work-arounds in .cxx
    target_compile_definitions(${TARGET} PRIVATE parallelproj1)
    target_link_libraries(${TARGET} PRIVATE parallelproj::parallelproj_c)
    if (parallelproj_built_with_CUDA)
      target_link_libraries(${TARGET} PRIVATE parallelproj::parallelproj_cuda)
      # variable to enable work-arounds in .cxx
      target_compile_definitions(${TARGET} PRIVATE parallelproj1_CUDA)
    endif()
  else()
    target_link_libraries(${TARGET} PRIVATE parallelproj::parallelproj)
  endif()
endif()

if (HAVE_HDF5)
  if (USE_HDF5_TARGET)
    target_link_libraries(${TARGET} PUBLIC ${HDF5_TARGET})
  else()
    # for GEHDF5, TODO remove once IO dependency added or GEHDF5Wrapper no longer includes H5Cpp.h
    target_include_directories(${TARGET} PRIVATE ${HDF5_INCLUDE_DIRS})
  endif()
endif()

if (STIR_WITH_CUDA)
  target_link_libraries(${TARGET} PUBLIC CUDA::cudart)
endif()

target_include_directories(${TARGET} PUBLIC #${CUVEC_INCLUDE_DIR})
    $<BUILD_INTERFACE:${CUVEC_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>)


if (NOT STIR_WITH_CUDA)
  target_compile_definitions(${TARGET} PUBLIC CUVEC_DISABLE_CUDA)
endif()

if(HAVE_PETSIRD)
  target_link_libraries(${TARGET} PUBLIC PETSIRD::petsird)
endif()
