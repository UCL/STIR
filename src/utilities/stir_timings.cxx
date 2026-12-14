/*
    Copyright (C) 2023, 2024 University College London
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details

*/

/*!
  \file
  \ingroup utilities
  \author Kris Thielemans

  \brief Perform timings

  This utility performs timings of various operations. This is mostly useful for developers,
  but you could use it to optimise the number of OpenMP threads to use for your data.

  Run the utility without any arguments to get a help message.
  If you want to know what is actually timed, you will have to look at the source code.
*/

#include "stir/KeyParser.h"
#include "stir/ProjDataInterfile.h"
#include "stir/ProjDataInMemory.h"
#include "stir/DiscretisedDensity.h"
#include "stir/VoxelsOnCartesianGrid.h"
#include "stir/IO/read_from_file.h"
#include "stir/IO/write_to_file.h"
#include "stir/BasicCoordinate.h"
#ifndef MINI_STIR
#  include "stir/recon_buildblock/ProjectorByBinPairUsingProjMatrixByBin.h"
#endif
#ifdef STIR_WITH_Parallelproj_PROJECTOR
#  include "stir/recon_buildblock/Parallelproj_projector/ProjectorByBinPairUsingParallelproj.h"
#endif
#ifndef MINI_STIR
#  include "stir/recon_buildblock/ProjMatrixByBinUsingRayTracing.h"
#  include "stir/recon_buildblock/PoissonLogLikelihoodWithLinearModelForMeanAndProjData.h"
#  include "stir/recon_buildblock/RelativeDifferencePrior.h"
#  include "stir/recon_buildblock/QuadraticPrior.h"

#  include "stir/recon_buildblock/GibbsQuadraticPenalty.h"
#  include "stir/recon_buildblock/GibbsRelativeDifferencePenalty.h"

#  ifdef STIR_WITH_CUDA
#    include "stir/recon_buildblock/CUDA/CudaRelativeDifferencePrior.h"
#  endif
// #include "stir/OSMAPOSL/OSMAPOSLReconstruction.h"
#endif
#include "stir/recon_buildblock/distributable_main.h"
#include "stir/warning.h"
#include "stir/error.h"
#include "stir/num_threads.h"
#include "stir/Verbosity.h"
#include <iostream>
#include <cstdlib>
#include <iomanip>
#include <chrono>
#include <thread>

static void
print_usage_and_exit()
{
  std::cerr << "\nUsage:\nstir_timings [--name some_string] [--threads num_threads] [--runs num_runs]\\\n"
            << "\t[--skip-BB 1] [--skip-PP 1] [--skip-PMRT 1] [--skip-priors 1] [--cpu-touch 1]\\\n"
            << "\t[--projector_par_filename parfile]\\\n"
            << "\t[--image image_filename]\\\n"
            << "\t--template-projdata template_proj_data_filename\n\n"
            << "skip BB: basic building blocks; PP: Parallelproj; PMRT: ray-tracing matrix; priors: prior timing\n"
            << "cpu-touch: in the prior timings, write the image (and input) on the CPU before each call and read the\n"
            << "  output after it, as a reconstruction does (matters for CUDA managed memory)\n\n"
            << "Timings are reported to stdout as:\n"
            << "name\ttiming_name\tCPU_time_in_ms\twall-clock_time_in_ms\n";
  std::cerr << "\nExample projector-pair par-file (the following corresponds to the PMRT configuration normally used)\n"
            << "projector pair parameters:=\n"
            << "   type := Matrix\n"
            << "   Projector Pair Using Matrix Parameters :=\n"
            << "     Matrix type := Ray Tracing\n"
            << "     Ray tracing matrix parameters :=\n"
            << "       number of rays in tangential direction to trace for each bin:= 5\n"
            << "       disable caching := 0\n"
            << "     End Ray tracing matrix parameters :=\n"
            << "   End Projector Pair Using Matrix Parameters :=\n"
            << "End:=\n";
  std::exit(EXIT_FAILURE);
}

START_NAMESPACE_STIR

class Timings : public TimedObject
{
  typedef void (Timings::*TimedFunction)();

public:
  //! Use as prefix for all output
  std::string name;
  // variables that select timings
  bool skip_BB;     //! skip basic building blocks
  bool skip_PMRT;   //! skip ProjMatrixByBinUsingRayTracing
  bool skip_PP;     //! skip Parallelproj
  bool skip_priors; //! skip GeneralisedPrior
  bool cpu_touch;   //! touch images on the CPU around each prior call
  // variables used for running timings
  shared_ptr<VoxelsOnCartesianGrid<float>> image_sptr;
  shared_ptr<VoxelsOnCartesianGrid<float>> input_sptr;
  shared_ptr<VoxelsOnCartesianGrid<float>> output_sptr;
  shared_ptr<ProjData> output_proj_data_sptr;
  shared_ptr<ProjDataInMemory> mem_proj_data_sptr;
  shared_ptr<ProjDataInMemory> mem_proj_data_sptr2;
  // added for xapyb testing
  shared_ptr<ProjDataInMemory> mem_proj_data_sptr3;
  //
  std::vector<float> v1;
  std::vector<float> v2;
  shared_ptr<ProjectorByBinPair> projectors_sptr;
#ifndef MINI_STIR
  shared_ptr<ProjectorByBinPairUsingProjMatrixByBin> pmrt_projectors_sptr;
#endif
#ifdef STIR_WITH_Parallelproj_PROJECTOR
  shared_ptr<ProjectorByBinPairUsingParallelproj> parallelproj_projectors_sptr;
#endif
  shared_ptr<ProjectorByBinPair> parsed_projectors_sptr;
  shared_ptr<ProjData> template_proj_data_sptr;
  shared_ptr<ExamInfo> exam_info_sptr;
#ifndef MINI_STIR
  shared_ptr<PoissonLogLikelihoodWithLinearModelForMeanAndProjData<DiscretisedDensity<3, float>>> objective_function_sptr;

  shared_ptr<GeneralisedPrior<DiscretisedDensity<3, float>>> prior_sptr;
#endif
  // basic methods
  Timings(const std::string& image_filename, const std::string& template_proj_data_filename)
  {
    if (!image_filename.empty())
      {
        this->image_sptr = read_from_file<VoxelsOnCartesianGrid<float>>(image_filename);
        this->input_sptr.reset(this->image_sptr->clone());
        this->input_sptr->fill(1.F);
        this->output_sptr.reset(this->image_sptr->clone());
        this->output_sptr->fill(0.F);
        // std::cout<<"image set"<<std::endl;
      }

    if (!template_proj_data_filename.empty())
      this->template_proj_data_sptr = ProjData::read_from_file(template_proj_data_filename);
  }

  void run_it(TimedFunction f, const std::string& item, const unsigned runs = 1);
  void run_projectors(const std::string& prefix, const shared_ptr<ProjectorByBinPair> proj_sptr, const unsigned runs);
  void run_all(const unsigned runs = 1);
  void init();

  // functions that are timed

  //! Test function that could be used to see if reported timings are correct
  /*! CPU time should be close to zero, wall-clock time close to 1123ms */
  void sleep()
  {
    std::this_thread::sleep_for(std::chrono::milliseconds(1123));
  }

  // Separating the copy and the operator timings
  template <class T>
  static void copy_add(T& t)
  {
    using clock = std::chrono::high_resolution_clock;

    auto t0 = clock::now();
    clock::time_point t1, t2;
    {
      T c(t);
      t1 = clock::now();

      c += t;
      t2 = clock::now();
    }
    // Measuring destructor
    auto t3 = clock::now();

    auto copy_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto add_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  }
  //

  // Copy Only
  template <class T>
  static void copy_only(T& t)
  {
    using clock = std::chrono::high_resolution_clock;

    auto t0 = clock::now();
    clock::time_point t1;
    {

      T c(t);

      t1 = clock::now();
    }
    // This is when it should be destroyed
    auto t2 = clock::now();

    auto copy_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Now measuring the destructor

    auto copydes_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  }

  template <class T>
  static void copy_mult(T& t)
  {
    T c(t);
    c *= t;
  }

  // operator sapyb/xapyb
  template <class T>
  static void do_xapyb(T& dst, T& x, T& y)
  {
    dst.xapyb(x, 2.F, y, 3.F);
  }

  void copy_image()
  {
    auto im = this->image_sptr->clone();
    delete im;
  }

  void copy_add_image()
  {
    copy_add(*this->image_sptr);
  }

  void copy_mult_image()
  {
    copy_mult(*this->image_sptr);
  }

  void xapyb_test()
  {
    this->mem_proj_data_sptr->xapyb(*this->mem_proj_data_sptr2, 2.F, *this->mem_proj_data_sptr3, 3.F);
  }

  void copy_std_vector()
  {
    std::copy(this->v1.begin(), this->v1.end(), this->v2.begin());
  }
  double inner_product(const DiscretisedDensity<3, float>& a, const DiscretisedDensity<3, float>& b)
  {
    assert(a.has_same_characteristics(b));
    return std::inner_product(a.begin_all(), a.end_all(), b.begin_all(), 0.0);
  }
  void create_std_vector()
  {
    std::vector<float> tmp(this->v1.size());
    tmp[0] = 1; // assign something to avoid compiler warnings of unused variable
  }
  //! create proj_data in memory object
  void create_proj_data_in_mem_no_init()
  {
    ProjDataInMemory tmp(this->template_proj_data_sptr->get_exam_info_sptr(),
                         this->template_proj_data_sptr->get_proj_data_info_sptr(),
                         /* initialise*/ false);
  }
  void create_proj_data_in_mem_init()
  {
    ProjDataInMemory tmp(this->template_proj_data_sptr->get_exam_info_sptr(),
                         this->template_proj_data_sptr->get_proj_data_info_sptr(),
                         /* initialise*/ true);
  }
  //! call ProjDataInMemory::fill(ProjDataInMemory&)
  void copy_only_proj_data_mem_to_mem()
  {
    this->mem_proj_data_sptr2->fill(*this->mem_proj_data_sptr);
  }

  //! copy from output_proj_data_sptr to new Interfile file
  void copy_proj_data_file_to_file()
  {
    ProjDataInterfile tmp(this->template_proj_data_sptr->get_exam_info_sptr(),
                          this->template_proj_data_sptr->get_proj_data_info_sptr(),
                          "my_timings_copy.hs");
    tmp.fill(*this->output_proj_data_sptr);
  }

  //! copy from output_proj_data_sptr to memory object
  void copy_proj_data_file_to_mem()
  {
    ProjDataInMemory tmp(this->template_proj_data_sptr->get_exam_info_sptr(),
                         this->template_proj_data_sptr->get_proj_data_info_sptr(),
                         /* initialise*/ false);
    tmp.fill(*this->output_proj_data_sptr);
  }

  //! copy from mem_proj_data_sptr to new Interfile file
  void copy_proj_data_mem_to_file()
  {
    ProjDataInterfile tmp(this->template_proj_data_sptr->get_exam_info_sptr(),
                          this->template_proj_data_sptr->get_proj_data_info_sptr(),
                          "my_timings_copy.hs");
    tmp.fill(*this->mem_proj_data_sptr);
  }

  //! copy from output_proj_data_sptr to memory object
  void copy_proj_data_mem_to_mem()
  {
    ProjDataInMemory tmp(this->template_proj_data_sptr->get_exam_info_sptr(),
                         this->template_proj_data_sptr->get_proj_data_info_sptr(),
                         /* initialise*/ false);
    tmp.fill(*this->mem_proj_data_sptr);
  }

  void copy_add_proj_data_mem()
  {
    copy_add(*this->mem_proj_data_sptr);
  }

  void copy_only_proj_data_mem()
  {
    copy_only(*this->mem_proj_data_sptr);
  }

  void copy_mult_proj_data_mem()
  {
    copy_mult(*this->mem_proj_data_sptr);
  }

  void projector_setup()
  {
    this->projectors_sptr->set_up(this->template_proj_data_sptr->get_proj_data_info_sptr(), this->image_sptr);
  }

  void forward_file()
  {
    this->projectors_sptr->get_forward_projector_sptr()->forward_project(*this->output_proj_data_sptr, *this->image_sptr);
  }
  void forward_memory()
  {
    this->projectors_sptr->get_forward_projector_sptr()->forward_project(*this->mem_proj_data_sptr, *this->image_sptr);
  }
  void back_file()
  {
    this->projectors_sptr->get_back_projector_sptr()->back_project(*this->image_sptr, *this->output_proj_data_sptr);
  }
  void back_memory()
  {
    this->projectors_sptr->get_back_projector_sptr()->back_project(*this->image_sptr, *this->mem_proj_data_sptr);
  }

#ifndef MINI_STIR
  void obj_func_set_up()
  {
    this->objective_function_sptr->set_up(this->image_sptr);
  }

  void obj_func_grad_no_sens()
  {
    auto im = this->image_sptr->clone();
    this->objective_function_sptr->compute_sub_gradient_without_penalty_plus_sensitivity(*im, *this->image_sptr, 0);
    delete im;
  }

  //! If cpu_touch is set, write (or read) one value per memory page, as a reconstruction does when it
  //! updates the image on the CPU (or reads the result). With CUDA managed memory this makes the pages
  //! move between CPU and GPU, so their cost is included in the timings.
  void touch_pages(Array<3, float>& a, const bool write)
  {
    if (!this->cpu_touch)
      return;
    volatile float* p = a.get_full_data_ptr();
    const std::size_t n = a.size_all();
    for (std::size_t i = 0; i < n; i += 4096 / sizeof(float))
      {
        if (write)
          p[i] = p[i];
        else
          (void)p[i];
      }
    a.release_full_data_ptr();
  }

  void prior_grad()
  {
    this->touch_pages(*this->image_sptr, true);
    this->prior_sptr->compute_gradient(*this->output_sptr, *this->image_sptr);
    this->touch_pages(*this->output_sptr, false);
  }

  void prior_grad_times_input()
  {
    // double result =this->prior_sptr->compute_gradient_times_input(*this->input_sptr, *this->image_sptr);
    // result += 2; // to avoid compiler warning about unused variable
    this->prior_sptr->compute_gradient_times_input(*this->input_sptr, *this->image_sptr);
  }

  void prior_value()
  {
    // auto v = this->prior_sptr->compute_value(*this->image_sptr);
    // v += 2; // to avoid compiler warning about unused variable
    this->touch_pages(*this->image_sptr, true);
    this->prior_sptr->compute_value(*this->image_sptr);
  }

  void prior_hessian()
  {

    BasicCoordinate<3, int> cord = make_coordinate(0, 0, 0);
    this->prior_sptr->compute_Hessian(*this->output_sptr, cord, *this->image_sptr);
  }

  void prior_hessian_times_input()
  {
    this->touch_pages(*this->image_sptr, true);
    this->touch_pages(*this->input_sptr, true);
    this->prior_sptr->accumulate_Hessian_times_input(*this->output_sptr, *this->image_sptr, *this->input_sptr);
    this->touch_pages(*this->output_sptr, false);
  }

  void prior_hessian_diag()
  {
    this->prior_sptr->compute_Hessian_diagonal(*this->output_sptr, *this->image_sptr);
  }
#endif
};

void
Timings::run_it(TimedFunction f, const std::string& item, const unsigned runs)
{
  this->start_timers(true);
  for (unsigned r = runs; r != 0; --r)
    (this->*f)();
  this->stop_timers();

  std::cout << name << '\t' << std::setw(32) << std::left << item << '\t' << std::fixed << std::setprecision(3) << std::setw(24)
            << std::right << this->get_CPU_timer_value() / runs * 1000 << '\t' << std::fixed << std::setprecision(3)
            << std::setw(24) << std::right << this->get_wall_clock_timer_value() / runs * 1000 << std::endl;
}

void
Timings::run_projectors(const std::string& prefix, const shared_ptr<ProjectorByBinPair> proj_sptr, const unsigned runs)
{
  this->projectors_sptr = proj_sptr;
  this->run_it(&Timings::projector_setup, prefix + "_projector_setup", 1);
  this->run_it(&Timings::forward_file, prefix + "_forward_file_first", 1);
  this->run_it(&Timings::forward_file, prefix + "_forward_file", runs);
  this->run_it(&Timings::forward_memory, prefix + "_forward_memory", runs);
  this->run_it(&Timings::back_file, prefix + "_back_file_first", 1);
  this->run_it(&Timings::back_file, prefix + "_back_file", runs);
  this->run_it(&Timings::back_memory, prefix + "_back_memory", runs);
#ifndef MINI_STIR
  this->objective_function_sptr->set_projector_pair_sptr(this->projectors_sptr);
  this->run_it(&Timings::obj_func_set_up, prefix + "_LogLik set_up", 1);
  this->run_it(&Timings::obj_func_grad_no_sens, prefix + "_LogLik grad_no_sens", 1);
#endif
}
void
Timings::run_all(const unsigned runs)
{
  this->init();
  // this->run_it(&Timings::sleep, "sleep", runs*1);
  this->output_proj_data_sptr->fill(1.F);
  if (!this->skip_BB)
    {
      this->mem_proj_data_sptr2
          = std::make_shared<ProjDataInMemory>(this->exam_info_sptr, this->template_proj_data_sptr->get_proj_data_info_sptr());
      // added for xapyb
      this->mem_proj_data_sptr3
          = std::make_shared<ProjDataInMemory>(this->exam_info_sptr, this->template_proj_data_sptr->get_proj_data_info_sptr());
      // initialize the new object
      this->mem_proj_data_sptr3->fill(*this->mem_proj_data_sptr);
      ///////////////
      this->v1.resize(this->template_proj_data_sptr->size_all());
      this->v2.resize(this->template_proj_data_sptr->size_all());
      this->run_it(&Timings::copy_image, "copy_image", runs * 20);
      this->run_it(&Timings::copy_add_image, "copy_add_image", runs * 20);
      this->run_it(&Timings::copy_mult_image, "copy_mult_image", runs * 20);
      // reference timings: std::vector should be fast
      this->run_it(&Timings::create_std_vector, "create_vector_of_size_projdata", runs * 2);
      this->run_it(&Timings::copy_std_vector, "copy_std_vector_of_size_projdata", runs * 2);
      // Testing xapyb operator timings
      this->run_it(&Timings::xapyb_test, "xapyb_operator", runs * 2);
      //
      v1.clear();
      v2.clear();
      this->run_it(&Timings::create_proj_data_in_mem_no_init, "create_proj_data_in_mem_no_init", runs * 2);
      this->run_it(&Timings::create_proj_data_in_mem_init, "create_proj_data_in_mem_init", runs * 2);
      this->run_it(&Timings::copy_only_proj_data_mem_to_mem, "copy_proj_data_mem_to_mem", runs * 2);
      this->run_it(&Timings::copy_proj_data_mem_to_mem, "create_copy_proj_data_mem_to_mem", runs * 2);
      this->mem_proj_data_sptr2.reset(); // no longer used
      // added for xapyb
      this->mem_proj_data_sptr3.reset(); // no longer used
      //
      this->run_it(&Timings::copy_proj_data_mem_to_file, "create_copy_proj_data_mem_to_file", runs * 2);
      this->run_it(&Timings::copy_proj_data_file_to_mem, "create_copy_proj_data_file_to_mem", runs * 2);
      this->run_it(&Timings::copy_proj_data_file_to_file, "create_copy_proj_data_file_to_file", runs * 2);
      // Added timing of copy only
      this->run_it(&Timings::copy_only_proj_data_mem, "copy_only_proj_data_mem", runs * 2);
      // End of copy only timing
      this->run_it(&Timings::copy_add_proj_data_mem, "copy_add_proj_data_mem", runs * 2);
      this->run_it(&Timings::copy_mult_proj_data_mem, "copy_mult_proj_data_mem", runs * 2);
    }
#ifndef MINI_STIR
  this->objective_function_sptr.reset(new PoissonLogLikelihoodWithLinearModelForMeanAndProjData<DiscretisedDensity<3, float>>);
  this->objective_function_sptr->set_proj_data_sptr(this->mem_proj_data_sptr);
  // this->objective_function.set_num_subsets(proj_data_sptr->get_num_views()/2);
  if (!this->skip_PMRT)
    {
      this->run_projectors("PMRT", this->pmrt_projectors_sptr, 1);
    }
#endif
#ifdef STIR_WITH_Parallelproj_PROJECTOR
  if (!skip_PP)
    {
      this->run_projectors("PP", this->parallelproj_projectors_sptr, runs);
    }
#endif
  if (parsed_projectors_sptr)
    {
      this->run_projectors("parsed", this->parsed_projectors_sptr, runs);
    }
    // write_to_file("my_timings_backproj.hv", *this->image_sptr);

#ifndef MINI_STIR
  if (!skip_priors)
    {
      {
        std::cout << std::endl;
        std::string name, value_str, grad_str, grad_times_input_str, hessian_str;
        std::ostringstream oss;
        std::cout << "CPU Timings: " << std::endl;
        double res = 0;
        std::cout << std::endl;

        // GibbsRDP

        this->prior_sptr = std::make_shared<GibbsRelativeDifferencePenalty<float>>(false, 1.F, 2.F, 1e-7F);
        this->prior_sptr->set_up(this->image_sptr);
        name = this->prior_sptr->get_registered_name();

        oss.str("");
        oss << name << " value (" << this->prior_sptr->compute_value(*this->image_sptr) << ")";
        value_str = oss.str();

        oss.str("");
        this->prior_sptr->compute_gradient(*this->output_sptr, *this->image_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        oss << name << " gradient "
            << "(sum = " << res << ") ";
        grad_str = oss.str();

        oss.str("");
        prior_sptr->accumulate_Hessian_times_input(*output_sptr, *image_sptr, *input_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        this->output_sptr->fill(0.F);
        oss << name << " Hessian_times_input "
            << "(sum = " << res << ") ";
        hessian_str = oss.str();

        this->run_it(&Timings::prior_value, value_str, runs * 10);
        this->run_it(&Timings::prior_grad, grad_str, runs * 10);
        this->run_it(&Timings::prior_hessian_times_input, hessian_str, runs * 10);
        this->prior_sptr = nullptr;

        // Original RDP
        std::cout << std::endl;
        this->prior_sptr = std::make_shared<RelativeDifferencePrior<float>>(false, 1.F, 2.F, 1e-7F);
        this->prior_sptr->set_up(this->image_sptr);
        name = this->prior_sptr->get_registered_name();

        oss.str("");
        oss << name << " value (" << this->prior_sptr->compute_value(*this->image_sptr) << ")";
        value_str = oss.str();

        oss.str("");
        this->prior_sptr->compute_gradient(*this->output_sptr, *this->image_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        oss << name << " gradient "
            << "(sum = " << res << ") ";
        grad_str = oss.str();

        oss.str("");
        prior_sptr->accumulate_Hessian_times_input(*output_sptr, *image_sptr, *input_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        this->output_sptr->fill(0.F);
        oss << name << " Hessian_times_input "
            << "(sum = " << res << ") ";
        hessian_str = oss.str();

        this->run_it(&Timings::prior_value, value_str, runs * 10);
        this->run_it(&Timings::prior_grad, grad_str, runs * 10);
        this->run_it(&Timings::prior_hessian_times_input, hessian_str, runs * 10);
        this->prior_sptr = nullptr;
      }
#  ifdef STIR_WITH_CUDA
      {
        std::string name, value_str, grad_str, grad_times_input_str, hessian_str;
        std::ostringstream oss;
        std::cout << std::endl;
        std::cout << std::endl;
        std::cout << "GPU Timings: " << std::endl;
        double res = 0;
        std::cout << std::endl;

        // GibbsRdp
        this->prior_sptr = std::make_shared<CudaGibbsRelativeDifferencePenalty<float>>(false, 1.F, 2.F, 1e-7F);
        this->prior_sptr->set_up(this->image_sptr);
        name = this->prior_sptr->get_registered_name();

        oss.str("");
        oss << name << " value (" << this->prior_sptr->compute_value(*this->image_sptr) << ")";
        value_str = oss.str();

        oss.str("");
        this->prior_sptr->compute_gradient(*this->output_sptr, *this->image_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        oss << name << " gradient "
            << "(sum = " << res << ") ";
        grad_str = oss.str();

        oss.str("");
        prior_sptr->accumulate_Hessian_times_input(*output_sptr, *image_sptr, *input_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        this->output_sptr->fill(0.F);
        oss << name << " Hessian_times_input "
            << "(sum = " << res << ") ";
        hessian_str = oss.str();

        this->run_it(&Timings::prior_value, value_str, runs * 10);
        this->run_it(&Timings::prior_grad, grad_str, runs * 10);
        this->run_it(&Timings::prior_hessian_times_input, hessian_str, runs * 10);
        this->prior_sptr = nullptr;

        // Original RDP
        std::cout << std::endl;
        this->prior_sptr = std::make_shared<CudaRelativeDifferencePrior<float>>(false, 1.F, 2.F, 1e-7F);
        this->prior_sptr->set_up(this->image_sptr);
        name = this->prior_sptr->get_registered_name();

        oss.str("");
        oss << name << " value (" << this->prior_sptr->compute_value(*this->image_sptr) << ")";
        value_str = oss.str();

        oss.str("");
        this->prior_sptr->compute_gradient(*this->output_sptr, *this->image_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        oss << name << " gradient "
            << "(sum = " << res << ") ";
        grad_str = oss.str();

        oss.str("");
        prior_sptr->accumulate_Hessian_times_input(*output_sptr, *image_sptr, *input_sptr);
        res = std::accumulate(this->output_sptr->begin_all(), this->output_sptr->end_all(), 0.F);
        this->output_sptr->fill(0.F);
        oss << name << " Hessian_times_input "
            << "(sum = " << res << ") ";
        hessian_str = oss.str();

        this->run_it(&Timings::prior_value, value_str, runs * 10);
        this->run_it(&Timings::prior_grad, grad_str, runs * 10);
        this->run_it(&Timings::prior_hessian_times_input, hessian_str, runs * 10);
        this->prior_sptr = nullptr;
      }
#  endif
    }
#endif
}

void
Timings::init()
{

  if (!this->template_proj_data_sptr)
    print_usage_and_exit();

  if (!image_sptr)
    {
      this->exam_info_sptr = this->template_proj_data_sptr->get_exam_info().create_shared_clone();
      this->image_sptr = std::make_shared<VoxelsOnCartesianGrid<float>>(
          this->exam_info_sptr, *this->template_proj_data_sptr->get_proj_data_info_sptr());
      this->image_sptr->fill(1.F);

      // fill with random values between 0 and 1
      std::mt19937 rng(42); // fixed seed for reproducibility
      std::uniform_real_distribution<float> dist(0.01F, 20.F);
      for (auto iter = this->image_sptr->begin_all(); iter != this->image_sptr->end_all(); ++iter)
        {
          *iter = dist(rng);
        }

      this->output_sptr.reset(this->image_sptr->clone());
      this->output_sptr->fill(0.F);
      this->input_sptr.reset(this->image_sptr->clone());
      this->input_sptr->fill(1.F);
    }
  else
    {
      this->exam_info_sptr = this->image_sptr->get_exam_info().create_shared_clone();

      if (this->image_sptr->get_exam_info().imaging_modality.is_unknown()
          && this->template_proj_data_sptr->get_exam_info().imaging_modality.is_known())
        {
          this->exam_info_sptr->imaging_modality = this->template_proj_data_sptr->get_exam_info().imaging_modality;
        }
      else if (this->image_sptr->get_exam_info().imaging_modality
               != this->template_proj_data_sptr->get_exam_info().imaging_modality)
        error("forward_project: Imaging modality should be the same for the image and the projection data");

      if (this->template_proj_data_sptr->get_exam_info().has_energy_information())
        {
          if (this->image_sptr->get_exam_info().has_energy_information())
            warning("Both image and template have energy information. Using the latter.");

          this->exam_info_sptr->set_energy_information_from(this->template_proj_data_sptr->get_exam_info());
        }
    }

  // projection data set-up
  {
    std::string output_filename = "my_timings.hs";
    this->output_proj_data_sptr = std::make_shared<ProjDataInterfile>(this->exam_info_sptr,
                                                                      this->template_proj_data_sptr->get_proj_data_info_sptr(),
                                                                      output_filename,
                                                                      std::ios::in | std::ios::out | std::ios::trunc);
    this->mem_proj_data_sptr
        = std::make_shared<ProjDataInMemory>(this->exam_info_sptr, this->template_proj_data_sptr->get_proj_data_info_sptr());
  }

  // projector set-up
  {
#ifndef MINI_STIR
    auto PM_sptr = std::make_shared<ProjMatrixByBinUsingRayTracing>();
    PM_sptr->set_num_tangential_LORs(5);
    this->pmrt_projectors_sptr = std::make_shared<ProjectorByBinPairUsingProjMatrixByBin>(PM_sptr);
#endif
#ifdef STIR_WITH_Parallelproj_PROJECTOR
    this->parallelproj_projectors_sptr = std::make_shared<ProjectorByBinPairUsingParallelproj>();
#endif
  }
}

END_NAMESPACE_STIR

#ifdef STIR_MPI
int
stir::distributable_main(int argc, char** argv)
#else
int
main(int argc, char** argv)
#endif
{
  using namespace stir;
  Verbosity::set(0);

  std::string image_filename;
  std::string template_proj_data_filename;
  std::string projector_par_filename;
  std::string prog_name = argv[0];
  unsigned num_runs = 3;
  int num_threads = get_default_num_threads();
  bool skip_BB = false;
  bool skip_PMRT = false;
  bool skip_PP = false;
  bool skip_priors = false;
  bool cpu_touch = false;
  // prefix output with this string
  std::string name;

  ++argv;
  --argc;
  while (argc > 1)
    {
      if (!strcmp(argv[0], "--name"))
        name = argv[1];
      else if (!strcmp(argv[0], "--image"))
        image_filename = argv[1];
      else if (!strcmp(argv[0], "--template-projdata"))
        template_proj_data_filename = argv[1];
      else if (!strcmp(argv[0], "--runs"))
        num_runs = std::atoi(argv[1]);
      else if (!strcmp(argv[0], "--threads"))
        num_threads = std::atoi(argv[1]);
      else if (!strcmp(argv[0], "--skip-BB"))
        skip_BB = std::atoi(argv[1]) != 0;
      else if (!strcmp(argv[0], "--skip-PMRT"))
        skip_PMRT = std::atoi(argv[1]) != 0;
      else if (!strcmp(argv[0], "--skip-PP"))
        skip_PP = std::atoi(argv[1]) != 0;
      else if (!strcmp(argv[0], "--skip-priors"))
        skip_priors = std::atoi(argv[1]) != 0;
      else if (!strcmp(argv[0], "--cpu-touch"))
        cpu_touch = std::atoi(argv[1]) != 0;
      else if (!strcmp(argv[0], "--projector_par_filename"))
        projector_par_filename = argv[1];
      else
        print_usage_and_exit();
      argv += 2;
      argc -= 2;
    }

  if (argc > 0)
    print_usage_and_exit();

  set_num_threads(num_threads);
  std::cerr << "Using " << num_threads << " threads.\n";

  Timings timings(image_filename, template_proj_data_filename);
  timings.name = name;
  timings.skip_BB = skip_BB;
  timings.skip_PMRT = skip_PMRT;
  timings.skip_PP = skip_PP;
  timings.skip_priors = skip_priors;
  timings.cpu_touch = cpu_touch;
  if (!projector_par_filename.empty())
    {
      KeyParser parser;
      parser.add_start_key("Projector pair parameters");
      parser.add_parsing_key("type", &timings.parsed_projectors_sptr);
      parser.add_stop_key("END");
      if (!parser.parse(projector_par_filename.c_str()))
        error("Error parsing " + projector_par_filename);
    }

  timings.run_all(num_runs);
  return EXIT_SUCCESS;
}
