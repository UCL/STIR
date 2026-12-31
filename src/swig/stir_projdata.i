/*
    Copyright (C) 2011-07-01 - 2012, Kris Thielemans
    Copyright (C) 2013, 2014, 2015, 2018 - 2022, 2023, 2025 - 2026 University College London
    Copyright (C) 2022 National Physical Laboratory
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/
/*!
  \file
  \brief Interface file for SWIG: stir::Scanner, stir::ProjDataInfo and stir::ProjData hierarchy

  \author Kris Thielemans
  \author Daniel Deidda
*/
%shared_ptr(stir::DetectorCoordinateMap)
%shared_ptr(stir::Scanner);
%shared_ptr(stir::ProjDataInfo);
%shared_ptr(stir::ProjDataInfoCylindrical);
%shared_ptr(stir::ProjDataInfoCylindricalArcCorr);
%shared_ptr(stir::ProjDataInfoCylindricalNoArcCorr);
%shared_ptr(stir::ProjDataInfoGeneric);
%shared_ptr(stir::ProjDataInfoGenericNoArcCorr);
%shared_ptr(stir::ProjDataInfoBlocksOnCylindricalNoArcCorr);

%shared_ptr(stir::DataWithProjDataInfo);
%shared_ptr(stir::ProjData);
%shared_ptr(stir::ProjDataFromStream);
%shared_ptr(stir::ProjDataInterfile);
%shared_ptr(stir::ProjDataInMemory);
%shared_ptr(stir::SegmentBySinogram<float>);
%shared_ptr(stir::SegmentByView<float>);
%shared_ptr(stir::Segment<float>);
%shared_ptr(stir::Sinogram<float>);
%shared_ptr(stir::Viewgram<float>);
%shared_ptr(stir::RelatedViewgrams<float>);

%include "stir/DetectorCoordinateMap.h"
%ignore stir::Scanner::get_detector_coordinate_map_sptr;
%newobject stir::Scanner::get_scanner_from_name;
%include "stir/Scanner.h"

%newobject stir::ProjDataInfo::ProjDataInfoGE;
%newobject stir::ProjDataInfo::ProjDataInfoCTI;
// ignore this to avoid problems with unique_ptr
%ignore stir::ProjDataInfo::construct_proj_data_info;
// make sure we can use the new name anyway (although this removes
// ProjDataInfoCTI from the target language)
// See also the %extend trick below which currently doesn't work
%rename(construct_proj_data_info) ProjDataInfoCTI;

// enable automatic down-casting to appropriate type
// WARNING: the order here is important. SWIG will check the types in order given,
// so if class A is derived from class B, you want to put A first.
// NOTE: I've tried to just use stir::ProjDataInfo as first argument, i.e. without all the variations,
// but those typemaps didn't match.
%define all_ProjDataInfo
                stir::ProjDataInfoBlocksOnCylindricalNoArcCorr,
                stir::ProjDataInfoGenericNoArcCorr,
                stir::ProjDataInfoCylindricalNoArcCorr,
                stir::ProjDataInfoCylindricalArcCorr
%enddef
%factory_shared(%arg(stir::ProjDataInfo&, stir::ProjDataInfo const&, stir::ProjDataInfo *, stir::ProjDataInfo const*),
                all_ProjDataInfo);
%formacro(ADD_REPR_PARAMETER_INFO, all_ProjDataInfo)

%include "stir/ProjDataInfo.h"

%include "stir/ProjDataInfoCylindrical.h"
%include "stir/ProjDataInfoCylindricalArcCorr.h"
%include "stir/ProjDataInfoCylindricalNoArcCorr.h"
%include "stir/ProjDataInfoPETScannerWithDiscreteDetectors.h"
%include "stir/ProjDataInfoGeneric.h"
%include "stir/ProjDataInfoGenericNoArcCorr.h"
%include "stir/ProjDataInfoBlocksOnCylindricalNoArcCorr.h"

// add Python friendly function that returns a value directly
// Currently, ProjDataInfoGenericNoArcCorr is derived from ProjDataInfoCylindricalNoArcCorr
// so we can define this for ProjDataInfoCylindricalNoArcCorr only.
// WARNING: once the hierarchy changes, this will have to be adapted.
%extend stir::ProjDataInfoCylindricalNoArcCorr {
    
stir::LORInAxialAndNoArcCorrSinogramCoordinates<float>
   get_lor(const Bin& bin)
   {
    stir::LORInAxialAndNoArcCorrSinogramCoordinates<float> lor;
    $self->get_LOR(lor,bin);
    return lor;
   }

#if 0
   /* Next currently doesn't work. The returned object is not usable in Python
      l = proj_data_info.get_all_det_pos_pairs_for_bin(bin)
      l[0].pos1()
      => TypeError: in method 'DetectionPositionPair_pos1_get', argument 1 of type 'stir::DetectionPositionPair< unsigned int > *'
   */
std::vector<DetectionPositionPair<>>
   get_all_det_pos_pairs_for_bin(const Bin& bin,
                                 bool ignore_non_spatial_dimensions = true) const
  {
    std::vector<DetectionPositionPair<>> dp_pos_pairs;
    $self->get_all_det_pos_pairs_for_bin(dp_pos_pairs, bin, ignore_non_spatial_dimensions);
    return dp_pos_pairs;
  }
#endif

stir::CartesianCoordinate3D<float>
    find_cartesian_coordinate_of_detection_1(const Bin bin) const 
{
    CartesianCoordinate3D<float> coord_1;
    CartesianCoordinate3D<float> coord_2;
    $self->find_cartesian_coordinates_of_detection(coord_1,
                                                   coord_2,
                                                   bin);
    
    return coord_1;
}

stir::CartesianCoordinate3D<float>
    find_cartesian_coordinate_of_detection_2(const Bin bin) const 
{
    CartesianCoordinate3D<float> coord_1;
    CartesianCoordinate3D<float> coord_2;
    $self->find_cartesian_coordinates_of_detection(coord_1,
                                                   coord_2,
                                                   bin);
    
    return coord_2;
}
}

// make sure that SWIG's down-casting (via %factory_shared) works
// It could have been ok as there's a get_proj_data_info() already,
// but for whatever reason, I still need a work-around.
%rename(get_proj_data_info) wrap_get_proj_data_info;
%include "stir/DataWithProjDataInfo.h"
%extend stir::DataWithProjDataInfo
{
  const ProjDataInfo& wrap_get_proj_data_info() const
  {
    return *this->proj_data_info_sptr;
  }
}

%nodefaultctor stir::Viewgram;
%nodefaultctor stir::Sinogram;
%include "stir/Viewgram.h"
%include "stir/RelatedViewgrams.h"
%include "stir/Sinogram.h"
%include "stir/Segment.h"
%include "stir/SegmentByView.h"
%include "stir/SegmentBySinogram.h"

#if 0
%extend stir::ProjDataInfo 
{
  // TODO this does not work due to %ignore statement above
  // work around the current SWIG limitation that it doesn't wrap unique_ptr. 
  // we do this with the crazy (and ugly) way to let SWIG create a new function
  // which is the same as the original, but returns a bare pointer.
  // (This will be wrapped as a shared_ptr in the end).
  // This work-around is fragile however as it depends on knowledge of the
  // exact signature of the function.
  static ProjDataInfo *
	  construct_proj_data_info(const shared_ptr<Scanner>& scanner_sptr,
		  const int span, const int max_delta,
		  const int num_views, const int num_tangential_poss,
		  const bool arc_corrected = true)
  {
    return 
      construct_proj_data_info(scanner_sptr,
                               span, max_delta, num_views, num_tangential_poss,
                               arc_corrected).get();
  }
}
#endif

// ignore this to avoid problems with unique_ptr, and add it later
%ignore stir::ProjData::get_subset;
// need to ignore the following due to https://github.com/swig/swig/issues/2634
%ignore stir::ProjData::operator+=;
%ignore stir::ProjData::operator-=;
%ignore stir::ProjData::operator*=;
%ignore stir::ProjData::operator/=;

%include "stir/ProjData.h"

%newobject stir::ProjData::get_subset;

namespace stir {
%extend ProjData
  {
    // work around the current SWIG limitation that it doesn't wrap unique_ptr. See above
    ProjDataInMemory* get_subset(const std::vector<int>& views)
    {
      return self->get_subset(views).release();
    }

#ifdef SWIGPYTHON
    %feature("autodoc", "create a stir 4D Array from the projection data. (Not to be confused with as_array() which returns a numpy.ndarray)") to_array;
    %newobject to_array;
    Array<4,float> to_array()
    { 
      Array<4,float> array = swigstir::projdata_to_4D(*$self);
      return array;
    }

    %newobject as_array();
    %feature("autodoc", "Create a new numpy array with same dimensions as the return of to_array().") as_array;
    PyObject* as_array() const
      {
        auto np_array = swigstir::create_nparray_for_proj_data(*$self);
        // TODO avoid making an extra copy, but this way, there's less code
        // and we don't depend on knowing internal details
        const Array<4,float> stir_array = swigstir::projdata_to_4D(*$self);
        swigstir::fill_nparray_from_iterator<float>(np_array, stir_array.begin_all());
        return PyArray_Return(np_array);
      }

    %feature("autodoc", "fill from a Python scalar, numpy array or iterator, e.g. array.fill(numpyarray.flat)") fill;
    void fill(PyObject* const arg)
    {
      if (PyIter_Check(arg))
      {
        // TODO avoid need for copy to Array
        Array<4,float> array = swigstir::create_array_for_proj_data(*$self);
	swigstir::fill_Array_from_Python_iterator(&array, arg);
        fill_from(*$self, array.begin_all(), array.end_all());
      }
      else if (PyArray_Check(arg))
      {
        auto np_arr = (PyArrayObject*)arg;
        if (static_cast<size_t>(PyArray_SIZE(np_arr)) != $self->size_all())
        {
          throw std::runtime_error("Array.fill needs to be called with numpy array of correct size");
        }
        // TODO avoid need for copy to Array
        Array<4,float> array = swigstir::create_array_for_proj_data(*$self);
	swigstir::fill_iterator_from_nparray<float>(array.begin_all(), np_arr);
        fill_from(*$self, array.begin_all(), array.end_all());
      }
      else
      {
	char str[1000];
	snprintf(str, 1000, "Wrong argument-type used for fill(): should be a scalar, numpy array or an iterator, but is of type %s",
		arg->ob_type->tp_name);
	throw std::invalid_argument(str);
      }
    }

#elif defined(SWIGMATLAB)
    %newobject to_matlab;
    mxArray * to_matlab()
    { 
      Array<4,float> array = swigstir::projdata_to_4D(*$self);
      return swigstir::Array_to_matlab(array); 
    }

    void fill(const mxArray *pm)
    { 
      Array<4,float> array;
      swigstir::fill_Array_from_matlab(array, pm, true);
      fill_from(*$self, array.begin_all(), array.end_all());
    }
#endif
  }

  // almost repetition of ProjData above, but avoid creating additional 4D arrays
  // we also need it as ProjDataInMemory has 2 fill() methods, and therefore SWIG doesn't use extended fill() from above
%extend ProjDataInMemory
  {
#ifdef SWIGPYTHON
    %feature("autodoc", "fill from a numpy.ndarray or Python iterator, e.g. proj_data.fill(numpyarray.flat)") fill;
    void fill(PyObject* const arg)
    {
      if (PyIter_Check(arg))
      {
	swigstir::fill_iterator_from_Python_iterator<float>($self->begin(), $self->end(), arg);
      }
      else if (PyArray_Check(arg))
      {
        auto np_arr = (PyArrayObject*)arg;
        if (static_cast<size_t>(PyArray_SIZE(np_arr)) != $self->size_all())
        {
          throw std::runtime_error("Array.fill needs to be called with numpy array of correct size");
        }
	swigstir::fill_iterator_from_nparray<float>($self->begin(), np_arr);
      }
      else
      {
	char str[1000];
	snprintf(str, 1000, "Wrong argument-type used for fill(): should be a scalar or an iterator or so, but is of type %s",
		arg->ob_type->tp_name);
	throw std::invalid_argument(str);
      } 
    }

    %newobject as_array();
    %feature("autodoc", "Create a new numpy array with same dimensions as the return of to_array().") as_array;
    PyObject* as_array() const
      {
        auto np_array = swigstir::create_nparray_for_proj_data(*$self);
        swigstir::fill_nparray_from_iterator<float>(np_array, $self->begin());
        return PyArray_Return(np_array);
      }

#elif defined(SWIGMATLAB)
    void fill(const mxArray *pm)
    { 
      Array<4,float> array;
      swigstir::fill_Array_from_matlab(array, pm, true);
      fill_from(*$self, array.begin_all(), array.end_all());
    }
#endif
  }

}

%include "stir/ProjDataFromStream.h"
%include "stir/ProjDataInterfile.h"
// need to ignore the following due to https://github.com/swig/swig/issues/2634
// note however that Python will implement them in terms of operator+, so the user doesn't know
%ignore stir::ProjDataInMemory::operator+=;
%ignore stir::ProjDataInMemory::operator-=;
%ignore stir::ProjDataInMemory::operator*=;
%ignore stir::ProjDataInMemory::operator/=;
%include "stir/ProjDataInMemory.h"

namespace stir { 
  %template(FloatViewgram) Viewgram<float>;
  %template(FloatRelatedViewgrams) RelatedViewgrams<float>;
  %template(FloatSinogram) Sinogram<float>;
  // TODO don't want to give a name
  %template(FloatSegment) Segment<float>;
  %template(FloatSegmentBySinogram) SegmentBySinogram<float>;
  %template(FloatSegmentByView) SegmentByView<float>;
  // should not have the following if using boost_smart_ptr.i
  //  %template(SharedScanner) boost::shared_ptr<Scanner>;
  //%template(SharedProjData) boost::shared_ptr<ProjData>;

}


%include "stir/SSRB.h"
%include "stir/inverse_SSRB.h"

%newobject stir::SSRB; /*(const stir::ProjDataInfo& in_proj_data_info,
                   const int num_segments_to_combine,
                   const int num_views_to_combine = 1,
                   const int num_tangential_poss_to_trim = 0,
                   const int max_in_segment_num_to_process = -1,
                   const int num_tof_bins_to_combine = 1);*/
