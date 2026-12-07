/*!

  \file
  \ingroup test

  \brief Test program for stir::SAFIRCListmodeInputFileFormat

  Checks that relative filenames in the SAFIR parameter file are found relative
  to the directory of that parameter file, as for Interfile headers, and that
  keywords missing from the parameter file get their default value.

  \author Tejaswi Naidu

*/
/*  Copyright (C) 2026, Tejaswi Naidu
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/

#include "stir/RunTests.h"
#include "stir/FilePath.h"
#include "stir/ExamInfo.h"
#include "stir/ProjDataInfo.h"
#include "stir/ProjDataInterfile.h"
#include "stir/Scanner.h"
#include "stir/listmode/ListModeData.h"
#include "stir/IO/read_from_file.h"
#include "stir/IO/SAFIRCListmodeInputFileFormat.h"
#include "stir/is_null_ptr.h"
#include <cstring>
#include <fstream>
#include <new>
#include <string>

START_NAMESPACE_STIR

/*!
  \ingroup test
  \brief Test class for reading SAFIR list-mode data via its parameter file
*/
class SAFIRCListmodeInputFileFormatTests : public RunTests
{
public:
  void run_tests() override;

private:
  //! Writes a template, a list-mode file and a parameter file into \a directory
  void
  write_files(const std::string& directory, const std::string& listmode_name_in_par, const std::string& template_name_in_par);
  //! Returns true if read_from_file<ListModeData> succeeds for \a par_filename
  bool can_read_listmode(const std::string& par_filename);
};

void
SAFIRCListmodeInputFileFormatTests::write_files(const std::string& directory,
                                                const std::string& listmode_name_in_par,
                                                const std::string& template_name_in_par)
{
  shared_ptr<Scanner> scanner_sptr(new Scanner(Scanner::SAFIRDualRingPrototype));
  scanner_sptr->set_up();
  shared_ptr<ProjDataInfo> proj_data_info_sptr(
      ProjDataInfo::construct_proj_data_info(scanner_sptr,
                                             /*span*/ 1,
                                             scanner_sptr->get_num_rings() - 1,
                                             /*views*/ scanner_sptr->get_num_detectors_per_ring() / 2,
                                             /*tang_pos*/ 64,
                                             /*arc_corrected*/ false));
  shared_ptr<ExamInfo> exam_info_sptr(new ExamInfo(ImagingModality::PT));
  {
    ProjDataInterfile template_proj_data(
        exam_info_sptr, proj_data_info_sptr, directory + "template.hs", std::ios::out | std::ios::trunc);
  }

  {
    // 32-byte header with the SAFIR signature, followed by one (empty) 8-byte event
    std::ofstream listmode_file((directory + "listmode.safir").c_str(), std::ios::binary);
    char header[32] = "SAFIR CListModeData";
    listmode_file.write(header, sizeof(header));
    const char event[8] = { 0 };
    listmode_file.write(event, sizeof(event));
  }

  std::ofstream par_file((directory + "listmode.par").c_str());
  par_file << "CListModeDataSAFIR Parameters:=\n"
           << "  listmode data filename:= " << listmode_name_in_par << "\n"
           << "  template projection data filename:= " << template_name_in_par << "\n"
           << "END CListModeDataSAFIR Parameters:=\n";
}

bool
SAFIRCListmodeInputFileFormatTests::can_read_listmode(const std::string& par_filename)
{
  try
    {
      shared_ptr<ListModeData> lm_data_sptr(read_from_file<ListModeData>(par_filename));
      return !is_null_ptr(lm_data_sptr) && lm_data_sptr->get_scanner().get_type() == Scanner::SAFIRDualRingPrototype;
    }
  catch (...)
    {
      return false;
    }
}

void
SAFIRCListmodeInputFileFormatTests::run_tests()
{
  std::cerr << "\n-------- Testing SAFIRCListmodeInputFileFormat --------\n";

  FilePath working_directory(FilePath::get_current_working_directory());
  const std::string directory_name = "test_SAFIR_listmode_dir";
  FilePath directory = working_directory.append(directory_name);
  std::string directory_with_separator = directory.get_as_string();
  FilePath::append_separator(directory_with_separator);

  {
    std::cerr << "Relative filenames, parameter file in another directory\n";
    write_files(directory_with_separator, "listmode.safir", "template.hs");
    check(can_read_listmode(directory_name + "/listmode.par"),
          "reading SAFIR list-mode data with filenames relative to the parameter file");
  }
  {
    std::cerr << "Absolute filenames\n";
    write_files(directory_with_separator, directory_with_separator + "listmode.safir", directory_with_separator + "template.hs");
    check(can_read_listmode(directory_name + "/listmode.par"), "reading SAFIR list-mode data with absolute filenames");
  }
  {
    // The parameter file has no "LOR randomization (Gaussian) sigma" keyword, so the default (0) has to be used.
    // Construct the file format object in memory filled with non-zero bytes, such that
    // a member that the constructor does not initialise is (in practice) not zero (see issue #1801).
    std::cerr << "Default LOR randomization sigma\n";
    write_files(directory_with_separator, "listmode.safir", "template.hs");
    typedef SAFIRCListmodeInputFileFormat<CListEventDataSAFIR> format_type;
    alignas(format_type) unsigned char buffer[sizeof(format_type)];
    std::memset(buffer, 0xff, sizeof(buffer));
    format_type* format_ptr = new (buffer) format_type;
    bool success = false;
    try
      {
        success = !is_null_ptr(format_ptr->read_from_file(directory_name + "/listmode.par"));
      }
    catch (...)
      {}
    format_ptr->~format_type();
    check(success, "reading SAFIR list-mode data without LOR randomization sigma in the parameter file");
  }
}

END_NAMESPACE_STIR

USING_NAMESPACE_STIR

int
main()
{
  SAFIRCListmodeInputFileFormatTests tests;
  tests.run_tests();
  return tests.main_return_value();
}
